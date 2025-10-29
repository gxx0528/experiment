# attacks/strategic.py
import numpy as np
import utils.config as config
import torch  # [SEED]


class HonestBehavior:
    """
    诚实行为的基类。
    """
    type = 'honest'

    # [SEED] 可复现的实例级随机源（NumPy + Torch）
    def __init__(self, seed: int | None = None):
        base_seed = seed if seed is not None else getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42))
        self.rng_np = np.random.default_rng(int(base_seed))
        self.torch_gen = torch.Generator()
        self.torch_gen.manual_seed(int(base_seed))

    def get_effective_epochs(self, local_epochs, round_num):
        """返回实际的本地训练轮数。"""
        return local_epochs

    def apply_update_manipulation(self, update):
        """对计算出的更新（delta）应用篡改。"""
        return update


class LazyTraining(HonestBehavior):
    """
    策略性恶意: 偷懒训练。
    参考PDF 6.1节: "Lazy training: Perform only 20% of local steps"
    """
    type = 'lazy_training'

    # 继承父类 __init__（携带 RNG）
    def get_effective_epochs(self, local_epochs, round_num):
        return max(1, int(local_epochs * 0.2))


class ColdStartDeception(HonestBehavior):
    """
    策略性恶意: 冷启动欺骗。
    参考PDF 6.1节: "Cold-start deception: Honest first 30% rounds then lazy"
    """
    type = 'cold_start_deception'

    # 继承父类 __init__（携带 RNG）
    def get_effective_epochs(self, local_epochs, round_num):
        cold_start_end_round = int(config.TOTAL_ROUNDS * 0.3)
        if round_num > cold_start_end_round:
            return max(1, int(local_epochs * 0.2))
        else:
            return local_epochs


class IntermittentParticipation(HonestBehavior):
    """
    策略性恶意: 间歇性参与。
    参考PDF 6.1节: "Intermittent participation: Randomly skip 50% rounds"
    选中时以 50% 概率“掉线”（训练0轮）。
    """
    type = 'intermittent_participation'

    # 继承父类 __init__（携带 RNG）
    def get_effective_epochs(self, local_epochs, round_num):
        # [SEED] 用实例级 RNG，保证同一 SEED 下掉线序列可复现
        if self.rng_np.random() < 0.5:
            return 0
        return local_epochs
