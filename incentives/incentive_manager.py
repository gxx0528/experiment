# incentives/incentive_manager.py
import utils.config as config
class IncentiveManager:
    """
    Manages the calculation of incentives (rewards) based on client performance.
    """

    def __init__(self, eta=None, **kwargs):
        # 兼容：若未传入 eta，则用全局配置；传了就用传入的
        self.eta = float(config.REWARD_ETA if eta is None else eta)

    def calculate_rewards(self, reputations_rt, last_alignments, eligible_client_ids=None):
        """
        计算奖励：Reward_i^t = eta * r_i^t * alpha_i^t
        - reputations_rt: 本轮开始前冻结的 r^t（字典：{cid: rep_t}）
        - last_alignments: 本轮计算得到的 alpha^t（字典：{cid: alpha_t}）
        - eligible_client_ids: 仅对这些客户端结算奖励（例如真实提交更新的客户端）
        """
        rewards = {}
        eligible_set = set(eligible_client_ids) if eligible_client_ids is not None else None

        for cid, rep_t in reputations_rt.items():
            if eligible_set is not None and cid not in eligible_set:
                continue
            alpha_t = last_alignments.get(cid, 0.0)
            rewards[cid] = self.eta * rep_t * alpha_t  # 允许出现负奖励（当 alpha_t < 0 时）
        return rewards

