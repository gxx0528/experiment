# fl/server.py
import torch
import numpy as np
import copy
from collections import OrderedDict,deque
from utils.training_utils import evaluate  # (修复) 导入 evaluate 而不是 evaluate_model
import utils.config as config


class Server:
    """
    Represents the central server in the federated learning setup.
    """

    def __init__(self, global_model, clients, aggregator, rep_manager, inc_manager, test_loader, device,
                 num_clients_per_round, apply_penalty=False):
        self.global_model = global_model
        self.clients = clients
        self.aggregator = aggregator
        self.rep_manager = rep_manager
        self.inc_manager = inc_manager
        self.test_loader = test_loader
        self.device = device
        self.num_clients_per_round = num_clients_per_round
        self.apply_penalty = apply_penalty

        # 维护一个客户端参与历史 (用于声誉计算)
        W = getattr(self.rep_manager, "window_size", getattr(config, "PARTICIPATION_WINDOW", 5))
        self.participation_history = {cid: deque(maxlen=W) for cid in range(len(clients))}

    def select_clients(self, round_num):
        """
        Selects a subset of clients for the current round.
        """
        # (新) 如果应用惩罚，根据声誉进行加权抽样
        if self.apply_penalty:
            reputations = self.rep_manager.get_all_reputations()
            client_ids = list(reputations.keys())

            # 声誉作概率权重（加小常数防 0 概率）
            probs = np.array([reputations[cid] for cid in client_ids]) + 0.01

            # 低于阈值的客户端，概率×0.1（注意使用 enumerate 的 idx 作为 probs 下标）
            for idx, cid in enumerate(client_ids):
                if reputations[cid] < config.PENALTY_THRESHOLD:
                    probs[idx] *= 0.1

            # 归一化
            probs_sum = np.sum(probs)
            if probs_sum == 0:
                probs = None  # 回退到均匀随机
            else:
                probs = probs / probs_sum

            selected_ids = np.random.choice(
                client_ids, self.num_clients_per_round, replace=False, p=probs
            )
        else:
            # 默认：均匀随机抽样
            selected_ids = np.random.choice(
                len(self.clients), self.num_clients_per_round, replace=False
            )

        selected_clients = [self.clients[i] for i in selected_ids]

        return selected_clients

    def train_round(self, round_num, local_epochs):
        """
        Coordinates one round of federated training.
        """
        # 1) 选人
        selected_clients = self.select_clients(round_num)
        selected_ids = [client.client_id for client in selected_clients]

        # 2) 广播全局模型
        global_state = self.global_model.state_dict()

        # 3) 客户端本地训练 & 收集更新
        updates = OrderedDict()
        client_data_sizes = {}
        actual_participation = {}
        for client in selected_clients:
            effective_epochs = client.train_local(global_state, local_epochs, round_num)
            participated = effective_epochs is not None and effective_epochs > 0
            actual_participation[client.client_id] = participated
            if participated:
                updates[client.client_id] = client.get_update(global_state)
                client_data_sizes[client.client_id] = client.get_data_size()

        # (新) 根据真实参与情况更新参与历史：仅真实提交更新的记为 1
        participated_ids = {cid for cid, flag in actual_participation.items() if flag}
        selected_id_set = set(selected_ids)
        participants_list = [cid for cid in selected_ids if cid in participated_ids]

        # 仅对被选中的客户端记录 0/1，未被选中的记为 None，避免把“未抽中”误判为缺席
        for cid in selected_id_set:
            if cid in participated_ids:
                self.participation_history[cid].append(1)
            else:
                self.participation_history[cid].append(0)

        non_selected_ids = set(range(len(self.clients))) - selected_id_set
        for cid in non_selected_ids:
            self.participation_history[cid].append(None)

        if not updates:
            print(f"警告: 第 {round_num} 轮没有收到任何有效更新。跳过聚合。")
            accuracy, loss = self.evaluate_global_model()
            return {
                'accuracy': accuracy,
                'loss': loss,
                'reputations': self.rep_manager.get_all_reputations(),
                'rewards': {},
                'participants': participants_list
            }

        # === 对齐(8)：冻结 r^t，用 r^t 计算本轮权重 φ^t ===
        reputations_for_weight = self.rep_manager.get_all_reputations()  # r^t

        aggregation_weights = self.aggregator.calculate_weights(
            reputations_for_weight,  # 只用 r^t
            client_data_sizes
        )

        # 过滤 0 权重
        valid_updates = {cid: updates[cid] for cid in aggregation_weights if aggregation_weights[cid] > 0}
        valid_weights = {cid: aggregation_weights[cid] for cid in aggregation_weights if aggregation_weights[cid] > 0}
        if not valid_updates:
            print(f"警告: 第 {round_num} 轮所有更新权重为0。跳过聚合。")
            accuracy, loss = self.evaluate_global_model()
            return {
                'accuracy': accuracy,
                'loss': loss,
                'reputations': self.rep_manager.get_all_reputations(),
                'rewards': {},
                'participants': participants_list
            }

        # 6) 聚合并更新全局模型（φ^t）
        global_delta = self.aggregator.aggregate_updates(valid_updates, valid_weights)
        self.update_global_model(global_delta)

        # 7) 聚合之后，更新声誉到 r^{t+1}（EMA）
        current_reputations = self.rep_manager.update_reputations(
            updates=updates,
            global_delta=global_delta,
            participation_history=self.participation_history,
            round_num=round_num,
            selected_client_ids=selected_ids
        )  # r^{t+1}

        # === 先按公式(9) 用 r^t 计算“原始奖励”，不做阈下清零 ===
        rewards_raw = self.inc_manager.calculate_rewards(
            reputations_for_weight,  # r^t
            self.rep_manager.get_last_alignments(),  # alpha^t（本轮评估缓存）
            eligible_client_ids=participated_ids
        )

        # === 惩罚放在 r^{t+1} 之后：阈下清零（可开关） ===
        if self.apply_penalty:
            rewards = {
                cid: (0.0 if current_reputations.get(cid, 0.0) < config.PENALTY_THRESHOLD else val)
                for cid, val in rewards_raw.items()
            }
        else:
            rewards = rewards_raw

        # 9) 评估
        accuracy, loss = self.evaluate_global_model()

        return {
            'accuracy': accuracy,
            'loss': loss,
            'reputations': current_reputations,  # 返回 r^{t+1}
            'rewards': rewards,  # 本轮奖励（按 r^t·alpha^t；阈下清零已基于 r^{t+1}）
            'participants': participants_list
        }

    def update_global_model(self, global_delta):
        """
        Updates the global model with the aggregated delta.
        """
        global_state = self.global_model.state_dict()
        for k in global_state:
            global_state[k] = (global_state[k].to(self.device) + global_delta[k].to(self.device)).cpu()
        self.global_model.load_state_dict(global_state)

    def evaluate_global_model(self):
        """
        Evaluates the global model on the test dataset.
        """
        # (修复) 调用 evaluate
        return evaluate(self.global_model, self.test_loader, self.criterion, self.device)

    @property
    def criterion(self):
        # 假设所有客户端使用相同的criterion，从第一个客户端获取
        # (这只是一个简便方法，在更复杂的设置中可能需要重构)
        if self.clients:
            return self.clients[0].criterion
        return torch.nn.CrossEntropyLoss()  # 默认

