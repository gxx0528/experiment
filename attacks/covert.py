# attacks/covert.py
import torch
import numpy as np
import utils.config as config
from .strategic import HonestBehavior


class GradientDrift(HonestBehavior):
    """
    隐形恶意: 梯度漂移。
    参考PDF 3.2节: "gradient drift manipulation"
    向更新中添加与其标准差成比例的噪声，使其偏离真实方向。
    """
    type = 'gradient_drift'

    # 继承父类 __init__（携带 RNG）
    def apply_update_manipulation(self, update):
        manipulated_update = {}
        for k, v in update.items():
            if v.dtype.is_floating_point:
                # [SEED] 使用实例级 Torch 生成器，保证可复现
                noise = torch.randn_like(v, generator=self.torch_gen)
                drift = noise * v.std() * config.DRIFT_LEVEL
                manipulated_update[k] = v + drift
            else:
                manipulated_update[k] = v
        return manipulated_update
