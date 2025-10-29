import torch
import numpy as np
import json
from collections import OrderedDict
import os
import random
from datetime import datetime
from utils.training_utils import set_global_seed

# 导入本地模块
import utils.config as config
from data.mnist import load_mnist
from data.cifar10 import load_cifar10
from models.model import CNNMnist, CNNCifar
from fl.client import Client
from fl.server import Server
from fl.aggregator import FedAvgAggregator, ReputationAggregator
from reputation.reputation_manager import ReputationManager
from incentives.incentive_manager import IncentiveManager
from utils.Logger import Logger
from attacks.attack_manager import assign_client_behaviors
from visualization.plot_metrics import plot_accuracy_curve, plot_loss_curve  # (更新) 导入 plot_loss_curve
from visualization.plot_reputation import plot_reputation_evolution, \
    plot_reputation_distribution  # (更新) 导入 plot_reputation_distribution
# (新) 导入恶意行为分配器


SEED = getattr(config, "SEED", 42)
set_global_seed(SEED)


def run_simulation(attack_mode):
    """
    (新) 封装单次完整的模拟流程，用于特定攻击模式。
    """
    print(f"\n=======================================================")
    print(f"===   开始模拟: 攻击模式 = {attack_mode}   ===")
    print(f"=======================================================")

    # (新) 1. 创建唯一的按时间戳的结果文件夹
    now = datetime.now()
    date_str = now.strftime("%m-%d")  # 格式: 10-27
    dataset_name = config.DATASET.upper()
    # (更新) 如果模式为 'none'，比例设为 0%
    if attack_mode == 'none':
        ratio_str = "0%"
    else:
        ratio_str = f"{int(config.STRATEGIC_CLIENT_RATIO * 100)}%"
    mode_str = attack_mode

    # 文件夹名: "MNIST_0%_none_10-27" 或 "MNIST_60%_mixed_10-27"
    folder_name = f"{dataset_name}_{ratio_str}_{mode_str}_{date_str}"
    results_dir = os.path.join("results", folder_name)
    os.makedirs(results_dir, exist_ok=True)
    print(f"结果将保存至: {results_dir}")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load Data and Partition
    if config.DATASET == 'mnist':
        client_dataloaders, test_loader = load_mnist()
        GlobalModel = CNNMnist
    elif config.DATASET == 'cifar10':
        client_dataloaders, test_loader = load_cifar10()
        GlobalModel = CNNCifar
    else:
        raise ValueError(f"Unknown dataset: {config.DATASET}")

    # 确保客户端数量与数据加载器数量一致
    if config.NUM_CLIENTS > len(client_dataloaders):
        print(f"警告: 配置的 NUM_CLIENTS ({config.NUM_CLIENTS}) 大于可用数据分区 ({len(client_dataloaders)}).")
        print(f"将使用 {len(client_dataloaders)} 作为客户端总数。")
        actual_num_clients = len(client_dataloaders)
    else:
        actual_num_clients = config.NUM_CLIENTS
        # 截取所需数量的数据加载器
        client_dataloaders = client_dataloaders[:actual_num_clients]

    print(f"Data loaded and partitioned for {actual_num_clients} clients.")

    # 3. Initialize Global Model
    global_model = GlobalModel().to(device)

    # 4. Initialize Managers
    rep_manager = ReputationManager(
        client_ids=list(range(actual_num_clients)),
        lambda1=config.LAMBDA1,
        lambda2=config.LAMBDA2,
        lambda3=config.LAMBDA3,
        gamma_mem=config.GAMMA_MEM,
        window_size=config.PARTICIPATION_WINDOW,
        init_strategy=config.INIT_REPUTATION_MODE,
        initial_value=config.INITIAL_REPUTATION_VALUE,
        warm_start_window=config.WARM_START_WINDOW
    )

    inc_manager = IncentiveManager(
        eta=config.REWARD_ETA,
        r_th=config.PENALTY_THRESHOLD
    )

    if config.USE_REPUTATION_AGG:
        aggregator = ReputationAggregator()
        print("Using Reputation-Aware Aggregator.")
    else:
        aggregator = FedAvgAggregator()
        print("Using Standard FedAvg Aggregator.")

    # 5. (重构) Initialize Clients (with behaviors)
    clients = []
    # (新) 调用 Attack Manager 分配行为
    client_behavior_models = assign_client_behaviors(
        actual_num_clients,
        attack_mode,
        config.STRATEGIC_CLIENT_RATIO,
        config.MIXED_ATTACK_DISTRIBUTION
    )

    for i in range(actual_num_clients):
        client = Client(
            client_id=i,
            model=GlobalModel().to(device),
            data_loader=client_dataloaders[i],
            criterion=torch.nn.CrossEntropyLoss(),
            learning_rate=config.LEARNING_RATE,
            device=device,
            behavior_model=client_behavior_models[i]  # (更新) 注入模型对象
        )
        clients.append(client)
    print(f"Initialized {len(clients)} clients.")

    # 6. Initialize Server
    server = Server(
        global_model=global_model,
        clients=clients,
        aggregator=aggregator,
        rep_manager=rep_manager,
        inc_manager=inc_manager,
        test_loader=test_loader,
        device=device,
        num_clients_per_round=config.CLIENTS_PER_ROUND,
        apply_penalty=config.APPLY_PENALTIES
    )

    print("Server initialized.")

    # 7. Initialize Logger
    logger = Logger()

    # 8. Start Training Loop
    print(f"Starting training for {config.TOTAL_ROUNDS} rounds...")
    for t in range(config.TOTAL_ROUNDS):
        # Server coordinates one round of training
        round_metrics = server.train_round(
            round_num=t,
            local_epochs=config.LOCAL_EPOCHS
        )

        # Log metrics
        logger.log_round(
            round_num=t,
            accuracy=round_metrics['accuracy'],
            loss=round_metrics['loss'],
            reputations=round_metrics['reputations'],
            rewards=round_metrics['rewards'],
            participants=round_metrics['participants']
        )

        if (t + 1) % 10 == 0 or t == 0:  # 每10轮打印一次
            print(f"  [Round {t + 1}/{config.TOTAL_ROUNDS}] "
                  f"Acc: {round_metrics['accuracy']:.4f} | "
                  f"Loss: {round_metrics['loss']:.4f}")

    print("Training finished.")

    # 9. (更新) Save Logs to results directory
    log_filename = os.path.join(results_dir, "training_log.json")  # (更新)
    logger.save(log_filename)
    print(f"Training logs saved to {log_filename}")

    # 10. (更新) Generate Visualizations to results directory
    history = logger.get_history()

    # Plot accuracy
    acc_plot_file = os.path.join(results_dir, "accuracy_curve.png")  # (更新)
    plot_accuracy_curve(history, acc_plot_file)
    print(f"Accuracy plot saved to {acc_plot_file}")

    # (新) Plot loss
    loss_plot_file = os.path.join(results_dir, "loss_curve.png")  # (新)
    plot_loss_curve(history, loss_plot_file)
    print(f"Loss plot saved to {loss_plot_file}")

    # Plot reputation for a subset of clients
    rep_plot_file = os.path.join(results_dir, "reputation_evolution.png")  # (更新)

    clients_to_plot = {}
    max_per_type = 3

    for client in clients:
        b_type = client.behavior_model.type
        if b_type not in clients_to_plot:
            clients_to_plot[b_type] = []
        if len(clients_to_plot[b_type]) < max_per_type:
            clients_to_plot[b_type].append(client.client_id)

    plot_rep_ids = [cid for cids in clients_to_plot.values() for cid in cids]

    plot_reputation_evolution(history, plot_rep_ids, rep_plot_file, clients)
    print(f"Reputation evolution plot saved to {rep_plot_file}")

    # (新) Plot reputation distribution
    rep_dist_file = os.path.join(results_dir, "reputation_distribution.png")  # (新)
    # 在第 1, 50, 100, 200 轮绘制
    rounds_to_plot_dist = [r for r in [1, 50, 100, 199] if r < config.TOTAL_ROUNDS]
    plot_reputation_distribution(history, rounds_to_plot_dist, rep_dist_file)
    print(f"Reputation distribution plot saved to {rep_dist_file}")


def main():
    """
    (新) 主函数现在循环配置中的所有攻击模式。
    """
    # (新) 确保 'results' 根文件夹存在
    os.makedirs("results", exist_ok=True)

    # 检查配置中是否有要运行的模式
    if not hasattr(config, 'MODES_TO_RUN') or not config.MODES_TO_RUN:
        print("错误: 在 config.py 中未找到或未定义 'MODES_TO_RUN' 列表。")
        print("将只运行 'none' 模式作为默认。")
        modes = ['none']
    else:
        modes = config.MODES_TO_RUN

    for mode in modes:
        # (更新) 修正当 mode='none' 时 ratio 仍然生效的问题
        original_ratio = config.STRATEGIC_CLIENT_RATIO
        if mode == 'none':
            config.STRATEGIC_CLIENT_RATIO = 0.0

        run_simulation(attack_mode=mode)

        # 恢复原始比例以供下次循环使用
        config.STRATEGIC_CLIENT_RATIO = original_ratio

    print("\n=======================================================")
    print("===   所有模拟已完成   ===")
    print(f"===   请检查 'results' 文件夹中新生成的子目录。   ===")
    print("=======================================================")


if __name__ == "__main__":
    main()