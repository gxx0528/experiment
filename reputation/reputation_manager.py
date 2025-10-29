# reputation/reputation_manager.py
import numpy as np
import torch
from collections import deque, defaultdict
from .metrics import (
    calc_gradient_alignment,
    calc_participation_rate,
    calc_update_variance
)


def _flatten_update(update_dict):
    """(辅助函数) 将OrderedDict或dict形式的模型更新展平为1D向量"""
    all_params = []
    if not update_dict:
        return torch.tensor([])
    # 确保按键排序以保持一致性
    try:
        sorted_keys = sorted(update_dict.keys())
    except TypeError:  # 捕获
        sorted_keys = update_dict.keys()

    for k in sorted_keys:
        if isinstance(update_dict[k], torch.Tensor):
            all_params.append(update_dict[k].view(-1))
    if not all_params:
        return torch.tensor([])
    return torch.cat(all_params)


class ReputationManager:
    """
    Manages client reputations, including initialization, updates, and history tracking.
    """

    def __init__(self, client_ids, lambda1, lambda2, lambda3, gamma_mem, window_size, init_strategy='fixed',
                 initial_value=0.5, warm_start_window=5):
        self.client_ids = client_ids
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.gamma_mem = gamma_mem
        self.window_size = window_size
        self.init_strategy = init_strategy
        self.initial_value = initial_value
        self.warm_start_window = warm_start_window

        # Store current reputations
        self.reputations = {cid: self.initial_value for cid in client_ids}

        # (修复) 移除 self.participation_history，因为它现在由 server 管理
        # Store history for metrics
        self.update_norm_history = {cid: deque(maxlen=window_size) for cid in client_ids}

        # History for warm-start
        self.warm_start_evals = {cid: [] for cid in client_ids}
        self.is_in_warm_start = {cid: (init_strategy == 'warm_start') for cid in client_ids}

        # Store last round's metrics for incentive manager
        self.last_alignments = {cid: 0.0 for cid in client_ids}

        self.init_reputation()

    def init_reputation(self):
        """
        Initializes reputation scores based on the chosen strategy.
        """
        if self.init_strategy == 'fixed':
            for cid in self.client_ids:
                self.reputations[cid] = self.initial_value
        elif self.init_strategy == 'warm_start':
            # Reputations start at initial_value and will be updated after warm_start_window
            for cid in self.client_ids:
                self.reputations[cid] = self.initial_value
        print(f"Reputations initialized with strategy: {self.init_strategy}")

    def update_reputations(self, updates, participation_history, round_num, global_delta, selected_client_ids=None):
        """
        (已修复) Updates the reputation for all clients after a training round.

        Args:
            updates (OrderedDict): {client_id: model_delta} for participants.
            participation_history (dict): {client_id: [0, 1, ...]} full history from server.
            round_num (int): The current training round.
            selected_client_ids (Iterable): IDs of clients selected in the current round.
        """

        # --- (新) 从 'updates' 参数派生内部变量 ---
        # (注意: 'updates' 只包含本轮实际参与并返回有效更新的客户端)
        participant_ids_with_updates = set(updates.keys())
        client_updates_vec = {}
        participant_norms = {}

        for cid in participant_ids_with_updates:
            flat_vec = _flatten_update(updates[cid])
            if flat_vec.numel() > 0:  # 确保向量不为空
                flat_vec = flat_vec.cpu()
                client_updates_vec[cid] = flat_vec
                participant_norms[cid] = flat_vec.norm().item()

        # 'participant_ids' 现在只包含那些提交了非空更新的客户端
        participant_ids = set(client_updates_vec.keys())
        selected_set = set(selected_client_ids) if selected_client_ids is not None else set()
        # --- 派生结束 ---

        # (修复) 检查是否没有有效更新
        if not global_delta:
            global_update_vec = None
        else:
            global_update_vec = _flatten_update(global_delta).cpu()
            if global_update_vec.numel() == 0 or global_update_vec.norm() == 0:
                global_update_vec = None

        # 参与者范数的中位数，用于识别“力度不足”的偷懒更新
        if participant_norms:
            norm_values = np.array(list(participant_norms.values()))
            reference_norm = float(np.median(norm_values))
            if reference_norm <= 0:
                reference_norm = None
        else:
            reference_norm = None

        # 2. Calculate metrics and Eval score for each client (遍历所有客户端)
        for cid in self.client_ids:

            # (修复) 使用传入的 participation_history 来计算 beta
            client_hist = participation_history.get(cid, [])
            beta = calc_participation_rate(client_hist, self.window_size)

            submitted_update = cid in participant_ids
            was_selected = cid in selected_set

            if submitted_update:
                client_vec = client_updates_vec[cid]

                # --- Metric Alpha (Gradient Alignment) ---
                if global_update_vec is not None:
                    alpha = calc_gradient_alignment(client_vec, global_update_vec)
                else:
                    alpha = 0.0  # 无法计算对齐度
                self.last_alignments[cid] = alpha  # Store for incentive manager
                alpha_normalized = (alpha + 1) / 2

                # --- Metric Gamma (Update Consistency + Magnitude) ---
                update_norm = participant_norms.get(cid, 0.0)
                self.update_norm_history[cid].append(update_norm)
                variance_term = calc_update_variance(self.update_norm_history[cid], self.window_size)
                variance_score = float(np.exp(variance_term))

                if reference_norm and reference_norm > 0:
                    magnitude_ratio = min(update_norm / reference_norm, 1.0)
                else:
                    magnitude_ratio = 1.0

                gamma_normalized = variance_score * magnitude_ratio

            else:
                # 案例 2: 客户端未参与或未提交有效更新
                self.last_alignments[cid] = 0.0
                alpha_normalized = 0.0

                if was_selected:
                    # 被选中但没有提交更新 -> 视为力度为 0
                    self.update_norm_history[cid].append(0.0)
                    gamma_normalized = 0.0
                else:
                    variance_term = calc_update_variance(self.update_norm_history[cid], self.window_size)
                    gamma_normalized = float(np.exp(variance_term))

            gamma_normalized = float(np.clip(gamma_normalized, 0.0, 1.0))

            eval_score = (self.lambda1 * alpha_normalized +
                          self.lambda2 * beta +
                          self.lambda3 * gamma_normalized)

            # 3. Handle Warm-Start or Update Reputation
            if self.is_in_warm_start[cid]:
                self.warm_start_evals[cid].append(eval_score)
                if len(self.warm_start_evals[cid]) >= self.warm_start_window:
                    # End warm-start: Set initial reputation to the average
                    self.reputations[cid] = np.mean(self.warm_start_evals[cid])
                    self.is_in_warm_start[cid] = False
                    # print(f"Client {cid} warm-start finished. Initial reputation set to: {self.reputations[cid]:.4f}")
            else:
                # 4. Apply EWMA update
                old_rep = self.reputations[cid]
                new_rep = (self.gamma_mem * old_rep) + (1 - self.gamma_mem) * eval_score
                self.reputations[cid] = new_rep

        return self.reputations.copy()  # (修复) 确保函数返回更新后的声誉

    def get_all_reputations(self):
        """ Returns the current reputation scores for all clients. """
        return self.reputations.copy()

    def get_last_alignments(self):
        """ Returns the last calculated alignment scores. """
        return self.last_alignments.copy()