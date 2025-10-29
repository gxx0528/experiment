# utils/config.py
"""
Central configuration file for all hyperparameters and settings.
"""

# --- Dataset Settings ---
SEED = 42
DATASET = 'cifar10'  # 'mnist' or 'cifar10'
NUM_CLIENTS = 100    # Total number of clients (PDF使用100)
IID = False            # True for IID, False for Non-IID
NON_IID_ALPHA = 0.5    # Dirichlet distribution parameter (PDF使用0.5)

# --- Training Settings ---
TOTAL_ROUNDS = 200     # (PDF使用200)
CLIENTS_PER_ROUND = 10 # Number of clients participating (PDF使用10%)
LOCAL_EPOCHS = 5       # Number of local training epochs on client (PDF使用5)
BATCH_SIZE = 32
LEARNING_RATE = 0.01
OPTIMIZER = 'sgd'      # 'sgd' or 'adam'

# --- Reputation Mechanism Settings ---
USE_REPUTATION_AGG = True # True to use ReputationAggregator, False for FedAvgAggregator

# Weights for Eval_i = lambda1*alpha + lambda2*beta + lambda3*gamma (PDF 6.1节使用 0.5, 0.3, 0.2)
LAMBDA1 = 0.5  # Weight for gradient alignment (alpha)
LAMBDA2 = 0.3  # Weight for participation stability (beta)
LAMBDA3 = 0.2  # Weight for update consistency (gamma)

# EWMA memory coefficient: r_i = gamma_mem * r_i_old + (1 - gamma_mem) * Eval_i (PDF 6.1节使用 0.9)
GAMMA_MEM = 0.9  # Memory factor (0 <= gamma_mem < 1)

PARTICIPATION_WINDOW = 5 # Sliding window size for participation (beta)
UPDATE_NORM_WINDOW = 5   # Sliding window size for update norm variance (gamma)

# --- Cold Start & Initialization Settings ---
INIT_REPUTATION_MODE = 'fixed'  # 'fixed' or 'warm_start'
INITIAL_REPUTATION_VALUE = 0.5  # Initial reputation for 'fixed' mode (PDF 6.1节使用 0.5)
WARM_START_WINDOW = 5           # Number of rounds for 'warm_start' evaluation

# --- Incentive/Penalty Settings ---
APPLY_PENALTIES = True     # Whether to apply penalties (e.g., reduce selection prob)
REWARD_ETA = 0.2             # Coefficient for positive reward calculation
PENALTY_THRESHOLD = 0.45      # Reputation threshold to apply penalties

# --- (重构) Attack & Strategic Behavior Settings ---

# 实验要运行的攻击模式列表。
# 'main.py' 将为列表中的 *每一种* 模式完整运行一次模拟。
# 可选项: 'none', 'strategic_only', 'covert_only', 'explicit_only', 'mixed'
MODES_TO_RUN = ['strategic_only']

# (参考PDF 6.1节: "total proportion delta ranging from 0% to 60%")
STRATEGIC_CLIENT_RATIO = 0.3  # 恶意/策略性客户端的总比例 (例如 0.6 对应 60%)

# 'mixed' 模式下 (模式4)，恶意客户端的类型分布
# (总和不必为1，会自动归一化)
MIXED_ATTACK_DISTRIBUTION = {
    'strategic': 0.5,  # 50% 的恶意客户端是策略性 (偷懒, 冷启动, 间歇)
    'covert': 0.3,     # 30% 是隐形 (梯度漂移)
    'explicit': 0.2,   # 20% 是显性 (噪声, 符号翻转)
}

# 攻击参数
NOISE_LEVEL = 1.0           # 拜占庭噪声的强度
SIGN_FLIP_SCALE = 5.0       # 符号翻转攻击的放大因子
DRIFT_LEVEL = 0.5           # 梯度漂移的强度