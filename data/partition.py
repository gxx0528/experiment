# data/partition.py
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader, Subset
import utils.config as config
from utils.training_utils import seed_worker, make_torch_generator

class CustomDataset(Dataset):
    """
    A custom dataset wrapper to work with Subset indices.
    """

    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        # Pre-apply default transform if subset transform is not provided
        if hasattr(self.dataset, 'transform') and self.dataset.transform is not None:
            self.default_transform = self.dataset.transform
        else:
            self.default_transform = lambda x: x

        # If a new transform is given, it overrides the default
        if self.transform is None:
            self.transform = self.default_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        img, label = self.dataset[original_idx]

        # Apply transform if it's not the default one (which is assumed to be already applied)
        if self.transform != self.default_transform:
            img = self.transform(img)

        return img, label


# [SEED] IID 划分（可复现）
def split_iid(dataset, num_clients, seed=None):
    rng = np.random.default_rng(seed or getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42)))
    all_idxs = rng.permutation(len(dataset)).tolist()
    shard_size = len(dataset) // num_clients
    dict_users = []
    for i in range(num_clients):
        start = i * shard_size
        end = (i + 1) * shard_size if i < num_clients - 1 else len(dataset)
        dict_users.append(all_idxs[start:end])
    return dict_users

# [SEED] Dirichlet 划分（可复现）
def split_non_iid_dirichlet(dataset, num_clients, alpha=0.5, seed=None):
    rng = np.random.default_rng(seed or getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42)))
    labels = np.array([y for _, y in dataset])
    num_classes = int(labels.max() + 1)
    class_indices = [np.where(labels == c)[0].tolist() for c in range(num_classes)]
    for c in range(num_classes):
        rng.shuffle(class_indices[c])

    label_distribution = rng.dirichlet([alpha] * num_clients, num_classes)  # (C, N)
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idxs = class_indices[c]
        n_c = len(idxs)
        if n_c == 0:
            continue
        # 按比例切片
        proportions = (label_distribution[c] / label_distribution[c].sum())
        counts = np.floor(proportions * n_c).astype(int)
        # 把剩余样本按概率分配
        for _ in range(n_c - counts.sum()):
            counts[rng.integers(0, num_clients)] += 1

        start = 0
        for i in range(num_clients):
            end = start + counts[i]
            client_indices[i].extend(idxs[start:end])
            start = end

    # 每客户端内部再洗牌
    for i in range(num_clients):
        rng.shuffle(client_indices[i])
    return client_indices

# [SEED] 为每个客户端创建 DataLoader（可复现）
def create_client_dataloaders(dataset, num_clients, iid, alpha, batch_size, seed=None):
    seed = seed or getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42))
    if iid:
        client_subsets = split_iid(dataset, num_clients, seed=seed)
    else:
        client_subsets = split_non_iid_dirichlet(dataset, num_clients, alpha=alpha, seed=seed)

    from torch.utils.data import DataLoader, Subset  # 局部导入，避免循环依赖
    g = make_torch_generator(seed)
    loaders = []
    for idxs in client_subsets:
        subset = Subset(dataset, idxs)
        loader = DataLoader(
            subset, batch_size=batch_size, shuffle=True,
            num_workers=0, worker_init_fn=seed_worker, generator=g  # [SEED]
        )
        loaders.append(loader)
    return loaders
