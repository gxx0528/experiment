# attacks/explicit.py
import torch
import numpy as np
import utils.config as config
from .strategic import HonestBehavior


class ByzantineNoise(HonestBehavior):
    """
    显性恶意: 拜占庭噪声。
    上传随机噪声而不是真实的更新。
    """
    type = 'byzantine_noise'

    # 继承父类 __init__（携带 RNG）
    def apply_update_manipulation(self, update):
        manipulated_update = {}
        for k, v in update.items():
            # [SEED] 用实例级生成器产生噪声
            noise = torch.randn_like(v, generator=self.torch_gen)
            manipulated_update[k] = noise * config.NOISE_LEVEL
        return manipulated_update


class SignFlip(HonestBehavior):
    """
    显性恶意: 符号翻转攻击。
    将更新向量反转，并可能放大。
    """
    type = 'sign_flip'

    # 继承父类 __init__
    def apply_update_manipulation(self, update):
        manipulated_update = {}
        for k, v in update.items():
            manipulated_update[k] = -v * config.SIGN_FLIP_SCALE
        return manipulated_update
