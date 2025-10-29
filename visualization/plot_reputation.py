# visualization/plot_reputation.py
import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_curve(history, outfile):
    """
    Plots the global model accuracy over training rounds.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['rounds'], history['accuracy'], marker='o', linestyle='-')
    plt.title(f'Global Model Accuracy (Mode: {outfile.split("_mode_")[-1].replace(".png", "")})')
    plt.xlabel('Training Round')
    plt.ylabel('Global Accuracy (%)')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()


def plot_loss_curve(history, outfile):
    """
    Plots the global model loss over training rounds.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history['rounds'], history['loss'], marker='o', linestyle='-', color='r')
    plt.title(f'Global Model Loss (Mode: {outfile.split("_mode_")[-1].replace(".png", "")})')
    plt.xlabel('Training Round')
    plt.ylabel('Global Loss')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()


def plot_reputation_evolution(history, client_ids, outfile, clients=None):
    """
    Plots the reputation evolution for a subset of clients.

    Args:
        history (dict): The log history from the Logger.
        client_ids (list): List of client IDs to plot.
        outfile (str): Filepath to save the plot.
        clients (list, optional): Client对象列表，用于获取行为类型.
    """
    plt.figure(figsize=(14, 8))

    num_rounds = len(history['rounds'])
    reputation_data = {cid: [] for cid in client_ids}

    # (新) 颜色和线型映射
    behavior_styles = {
        'honest': {'color': 'green', 'linestyle': '-'},
        'lazy_training': {'color': 'red', 'linestyle': '--'},
        'cold_start_deception': {'color': 'blue', 'linestyle': ':'},
        'intermittent_participation': {'color': 'orange', 'linestyle': '--'},
        'gradient_drift': {'color': 'brown', 'linestyle': (0, (3, 1, 1, 1))},  # 稀疏点划线
        'byzantine_noise': {'color': 'purple', 'linestyle': '-.'},
        'sign_flip': {'color': 'magenta', 'linestyle': '-.'},
        'unknown': {'color': 'gray', 'linestyle': ':'}
    }

    # Extract reputation for specified clients
    for r in range(num_rounds):
        round_reputations = history['reputations'][r]
        for cid in client_ids:
            if cid in round_reputations:
                reputation_data[cid].append(round_reputations[cid])
            else:
                # 如果客户端不在日志中 (例如从未被选中), 记为 nan
                reputation_data[cid].append(np.nan)

    # Plot
    plotted_behaviors = set()  # 用于生成唯一的图例

    for cid in client_ids:
        # (更新) 从 clients 列表获取行为
        behavior = 'unknown'
        if clients and len(clients) > cid:
            behavior = clients[cid].behavior_model.type

        style = behavior_styles.get(behavior, behavior_styles['unknown'])

        # 仅当有数据时才设置标签
        label = None
        if behavior not in plotted_behaviors:
            label = f'Type: {behavior}'
            plotted_behaviors.add(behavior)

        plt.plot(history['rounds'], reputation_data[cid],
                 marker='.',
                 markersize=2,
                 linestyle=style['linestyle'],
                 color=style['color'],
                 label=label,
                 alpha=0.7)

    plt.title(f'Client Reputation Evolution (Mode: {outfile.split("_mode_")[-1].replace(".png", "")})')
    plt.xlabel('Training Round')
    plt.ylabel('Reputation Score')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()


def plot_reputation_distribution(history, rounds_to_plot, outfile):
    """
    Plots the distribution of all client reputations at specific rounds.
    """
    plt.figure(figsize=(12, 7))

    data_to_plot = []
    round_labels = []

    for r in rounds_to_plot:
        if r < len(history['reputations']):
            reps = list(history['reputations'][r].values())
            data_to_plot.append(reps)
            round_labels.append(f'Round {r}')

    if not data_to_plot:
        print("No data to plot for reputation distribution.")
        return

    plt.boxplot(data_to_plot, labels=round_labels)
    plt.title(f'Reputation Distribution (Mode: {outfile.split("_mode_")[-1].replace(".png", "")})')
    plt.xlabel('Training Round')
    plt.ylabel('Reputation Score')
    plt.grid(True, axis='y')
    plt.savefig(outfile)
    plt.close()

