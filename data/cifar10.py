# data/cifar10.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from .partition import create_client_dataloaders
import utils.config as config

# [SEED] imports
from utils.training_utils import seed_worker, make_torch_generator


def load_cifar10():
    """
    Loads CIFAR-10 dataset and partitions it for clients.
    Returns:
        client_dataloaders: List[DataLoader] for each client (train loaders)
        test_loader: DataLoader for global evaluation
    """
    # [SEED] single source
    seed = getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42))

    # Transforms
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    data_root = getattr(config, "DATA_ROOT", "./data")

    # Datasets
    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=transform_test
    )

    # Per-client train loaders (deterministic with seed)
    client_dataloaders = create_client_dataloaders(
        train_dataset,
        num_clients=config.NUM_CLIENTS,
        iid=config.IID,
        alpha=config.NON_IID_ALPHA,
        batch_size=config.BATCH_SIZE,
        seed=seed,  # [SEED]
    )

    # Global test loader (deterministic workers)
    g = make_torch_generator(seed)  # [SEED]
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE * 2,
        shuffle=False,
        num_workers=0,
        worker_init_fn=seed_worker,  # [SEED]
        generator=g,                 # [SEED]
    )

    return client_dataloaders, test_loader
