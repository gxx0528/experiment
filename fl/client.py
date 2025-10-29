# fl/client.py
import torch
import torch.optim as optim
from collections import OrderedDict
from utils.training_utils import train_one_epoch
import utils.config as config


# (不再需要导入 BehaviorModel, 因为它是从 main.py 注入的)

class Client:
    """
    Represents a client in the federated learning setup.
    (此类与恶意行为解耦)
    """

    def __init__(self, client_id, model, data_loader, criterion, learning_rate, device, behavior_model):
        self.client_id = client_id
        self.model = model
        self.data_loader = data_loader
        self.criterion = criterion
        self.device = device

        # (更新) 注入行为模型对象
        # behavior_model 是一个像 HonestBehavior, LazyTraining 等的实例
        self.behavior_model = behavior_model

        # 记录最近一次实际执行的本地 epoch 数，供服务器判定是否真正参与
        self.last_effective_epochs = 0

        if config.OPTIMIZER == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        elif config.OPTIMIZER == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_local(self, global_model_state, local_epochs, round_num):
        """
        Trains the client's model locally.

        Args:
            global_model_state (OrderedDict): State dict of the global model.
            local_epochs (int): *Configured* number of epochs.
            round_num (int): The current global round number (for strategic behaviors).
        """
        # Load the global model state
        self.model.load_state_dict(global_model_state)

        # (更新) 根据行为模型获取 *实际* 执行的训练轮数
        effective_epochs = self.behavior_model.get_effective_epochs(local_epochs, round_num)
        self.last_effective_epochs = effective_epochs

        if effective_epochs == 0:
            # (新) 如果训练0轮 (例如 'IntermittentParticipation')，直接跳过
            return 0

        self.model.train()
        for epoch in range(effective_epochs):
            train_one_epoch(
                self.model,
                self.data_loader,
                self.optimizer,
                self.criterion,
                self.device
            )

        return effective_epochs

    def get_update(self, global_model_state):
        """
        Calculates the model update (delta_w = local_w - global_w).
        Applies malicious manipulation if applicable.

        Args:
            global_model_state (OrderedDict): State dict of the global model.

        Returns:
            OrderedDict: The (potentially manipulated) model update (delta).
        """
        local_state = self.model.state_dict()
        update = OrderedDict()

        # 1. 计算原始更新
        for k in local_state:
            update[k] = local_state[k].to('cpu') - global_model_state[k].to('cpu')

        # 2. (更新) 应用恶意行为篡改
        manipulated_update = self.behavior_model.apply_update_manipulation(update)

        return manipulated_update

    def get_data_size(self):
        """
        Returns the size of the client's local dataset.
        """
        return len(self.data_loader.dataset)

