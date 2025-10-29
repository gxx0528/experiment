# attacks/attack_manager.py
import numpy as np
import utils.config as config
from .strategic import HonestBehavior, LazyTraining, ColdStartDeception, IntermittentParticipation
from .covert import GradientDrift
from .explicit import ByzantineNoise, SignFlip

# 定义每种类型的模型池
STRATEGIC_MODELS = [LazyTraining, ColdStartDeception, IntermittentParticipation]
COVERT_MODELS = [GradientDrift]
EXPLICIT_MODELS = [ByzantineNoise, SignFlip]


def assign_client_behaviors(num_clients, attack_mode, strategic_ratio, mixed_distribution, seed=None):
    """
    为所有客户端分配行为模型对象（可复现）。
    - 若 seed 为 None，则使用 config.SEED / RANDOM_SEED。
    """
    # [SEED] 本地 RNG（不污染全局 np.random）
    base_seed = seed if seed is not None else getattr(config, "SEED", getattr(config, "RANDOM_SEED", 42))
    rng = np.random.default_rng(base_seed)

    num_strategic = int(num_clients * strategic_ratio)
    num_honest = num_clients - num_strategic

    # 初始化 N 个诚实客户端（诚实行为本身不需要随机，但为一致性传同一基种子）
    behavior_models = [HonestBehavior(seed=base_seed + 1) for _ in range(num_honest)]

    if num_strategic == 0 or attack_mode == 'none':
        # [SEED] 稳定洗牌
        perm = rng.permutation(len(behavior_models))
        behavior_models = [behavior_models[i] for i in perm]
        return behavior_models

    # --- 根据 attack_mode 决定恶意客户端的类型 ---
    model_pool = []
    dist = []

    if attack_mode == 'strategic_only':
        model_pool = STRATEGIC_MODELS
        dist = [1.0 / len(model_pool)] * len(model_pool)

    elif attack_mode == 'covert_only':
        model_pool = COVERT_MODELS
        dist = [1.0 / len(model_pool)] * len(model_pool)

    elif attack_mode == 'explicit_only':
        model_pool = EXPLICIT_MODELS
        dist = [1.0 / len(model_pool)] * len(model_pool)

    elif attack_mode == 'mixed':
        # 从 mixed_distribution 读取“策略/隐形/显性”三类的占比，并均分到各模型
        if mixed_distribution.get('strategic', 0) > 0 and STRATEGIC_MODELS:
            model_pool.extend(STRATEGIC_MODELS)
            prob_per_model = mixed_distribution['strategic'] / len(STRATEGIC_MODELS)
            dist.extend([prob_per_model] * len(STRATEGIC_MODELS))

        if mixed_distribution.get('covert', 0) > 0 and COVERT_MODELS:
            model_pool.extend(COVERT_MODELS)
            prob_per_model = mixed_distribution['covert'] / len(COVERT_MODELS)
            dist.extend([prob_per_model] * len(COVERT_MODELS))

        if mixed_distribution.get('explicit', 0) > 0 and EXPLICIT_MODELS:
            model_pool.extend(EXPLICIT_MODELS)
            prob_per_model = mixed_distribution['explicit'] / len(EXPLICIT_MODELS)
            dist.extend([prob_per_model] * len(EXPLICIT_MODELS))

        dist_sum = float(sum(dist))
        if dist_sum == 0 or not model_pool:
            # 兜底：均匀混合
            model_pool = STRATEGIC_MODELS + COVERT_MODELS + EXPLICIT_MODELS
            if not model_pool:
                perm = rng.permutation(len(behavior_models))
                behavior_models = [behavior_models[i] for i in perm]
                return behavior_models
            dist = [1.0 / len(model_pool)] * len(model_pool)
        else:
            dist = [d / dist_sum for d in dist]
    else:
        raise ValueError(f"未知的攻击模式: {attack_mode}")

    # --- 从模型池中带权抽样 num_strategic 个实例（可复现） ---
    choices_indices = rng.choice(len(model_pool), size=num_strategic, p=dist)
    strategic_models = []
    for j, idx in enumerate(choices_indices):
        cls = model_pool[idx]
        # [SEED] 给每个恶意客户端分配独立子种子，避免共享序列
        strategic_models.append(cls(seed=base_seed + 1000 + j))

    behavior_models.extend(strategic_models)
    # [SEED] 最终位置洗牌（可复现）
    perm = rng.permutation(len(behavior_models))
    behavior_models = [behavior_models[i] for i in perm]

    # --- 打印分配结果（只读不影响 RNG） ---
    print(f"\n--- 恶意行为已分配 (模式: {attack_mode}, 比例: {strategic_ratio * 100}%) ---")
    print(f"  诚实客户端: {num_honest}")
    print(f"  恶意/策略客户端: {num_strategic}")
    counts = {}
    for m in behavior_models:
        if getattr(m, "type", "honest") != 'honest':
            counts[m.type] = counts.get(m.type, 0) + 1
    for m_type, count in counts.items():
        if count > 0:
            print(f"    - {m_type}: {count}")
    print("-----------------------------------------------------")

    return behavior_models
