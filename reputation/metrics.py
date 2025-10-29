# reputation/metrics.py
import torch
import torch.nn.functional as F
import numpy as np
from collections import deque


def flatten_model_updates(update_ordered_dict):
    """
    Flattens an OrderedDict of model update tensors into a single 1D vector.
    """
    # Filter out non-tensor values (if any) and flatten
    tensors = [param.detach().cpu().view(-1) for param in update_ordered_dict.values() if
               isinstance(param, torch.Tensor)]
    if not tensors:
        return torch.tensor([])
    return torch.cat(tensors)


def calc_gradient_alignment(client_update_vec, global_update_vec):
    """
    Calculates gradient consistency (alpha) using cosine similarity.

    Args:
        client_update_vec (torch.Tensor): 1D tensor of client update.
        global_update_vec (torch.Tensor): 1D tensor of global update.

    Returns:
        float: Cosine similarity score [-1, 1].
    """
    if client_update_vec.norm() == 0 or global_update_vec.norm() == 0:
        return 0.0  # Avoid division by zero

    # Add small epsilon for numerical stability
    epsilon = 1e-8
    score = F.cosine_similarity(client_update_vec, global_update_vec, dim=0, eps=epsilon)

    # Clamp to [-1, 1] just in case of numerical issues
    return torch.clamp(score, -1.0, 1.0).item()


def calc_participation_rate(client_participation_history, window_size):
    """
    Calculates participation stability (beta) over a sliding window.

    Args:
        client_participation_history (deque): Deque of 0s (missed) and 1s (participated).
        window_size (int): The size of the sliding window.

    Returns:
        float: Participation rate [0, 1].
    """
    if len(client_participation_history) == 0:
        return 1.0  # No history yet -> assume full availability

    # 只用最近 window_size 条，过滤掉 None（表示未被选中）
    seq = [v for v in list(client_participation_history)[-window_size:] if v is not None]
    if not seq:
        return 1.0  # 最近窗口内没有被选中过，不作惩罚

    return float(np.mean(seq))


def calc_update_variance(client_update_norm_history, window_size):

    # 只用最近 window_size 条
    seq = list(client_update_norm_history)[-window_size:]
    if len(seq) < 2:
        return 0.0
    variance = np.var(seq)
    return -float(variance)

