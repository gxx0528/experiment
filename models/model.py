# models/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNMnist(nn.Module):
    """
    用于 MNIST 的简单 CNN 模型 (PDF 6.1节)。
    (2 conv + 2 FC layers)
    """
    def __init__(self):
        super(CNNMnist, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(4 * 4 * 64, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 4 * 4 * 64)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class CNNCifar(nn.Module):
    """
    (已修复) 恢复为经典的 LeNet 架构 (2-conv, 3-FC)
    这是 FedAvg 论文中用于 CIFAR-10 的标准模型。
    """
    def __init__(self):
        super(CNNCifar, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        # (32 - 5 + 0) / 1 + 1 = 28 -> pool -> 14
        # (14 - 5 + 0) / 1 + 1 = 10 -> pool -> 5
        # 展平后: 16 * 5 * 5
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10) # 3-FC

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # 展平
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x) # 最后一层无激活
        return x

