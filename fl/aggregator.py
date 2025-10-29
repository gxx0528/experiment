# fl/aggregator.py
import torch
import copy
from collections import OrderedDict
import numpy as np


class FedAvgAggregator:
    """
    Standard FedAvg aggregator.
    Aggregates based on the number of data samples (data size).
    """

    def __init__(self, **kwargs):
        pass  # FedAvg不需要额外参数

    def calculate_weights(self, reputations, client_data_sizes):
        """
        Calculates aggregation weights based on data size.
        'reputations' argument is ignored here.
        """
        if not client_data_sizes:
            return {}

        total_data = sum(client_data_sizes.values())
        if total_data == 0:
            return {cid: 0.0 for cid in client_data_sizes}

        weights = {
            cid: (client_data_sizes[cid] / total_data)
            for cid in client_data_sizes
        }
        return weights

    def aggregate_updates(self, updates, weights):
        """
        Aggregates model updates using weighted average.
        """
        if not updates:
            return OrderedDict()

        # Initialize an empty update
        aggregated_delta = OrderedDict()

        # Get one update to initialize structure
        sample_update = next(iter(updates.values()))
        for k in sample_update:
            aggregated_delta[k] = torch.zeros_like(sample_update[k], dtype=torch.float32)

        # Perform weighted average
        for cid, delta in updates.items():
            weight = weights.get(cid, 0)
            if weight == 0:
                continue

            for k in aggregated_delta:
                if k in delta:
                    aggregated_delta[k] += delta[k].to(aggregated_delta[k].device) * weight

        return aggregated_delta


class ReputationAggregator:
    """
    Reputation-Aware Aggregator.
    Aggregates based on both reputation and data size.
    (PDF - 公式 8)
    """

    def __init__(self, min_reputation=0.01, **kwargs):
        # 最小声誉值，确保新客户端或低声誉客户端仍有微小权重
        self.min_reputation = min_reputation

    def calculate_weights(self, reputations, client_data_sizes):
        """
        Calculates aggregation weights based on reputation and data size.
        weight_i = (rep_i * data_i) / sum(rep_j * data_j)
        """
        if not client_data_sizes:
            return {}

        raw_weights = {}
        total_weight = 0.0

        for cid, data_size in client_data_sizes.items():
            # 获取声誉，如果不存在则使用最小值
            rep = reputations.get(cid, self.min_reputation)

            # 确保声誉至少为 min_reputation
            effective_rep = max(rep, self.min_reputation)

            w = effective_rep * data_size
            raw_weights[cid] = w
            total_weight += w

        if total_weight == 0:
            return {cid: 0.0 for cid in client_data_sizes}

        # 归一化权重
        normalized_weights = {
            cid: (w / total_weight)
            for cid, w in raw_weights.items()
        }
        return normalized_weights

    def aggregate_updates(self, updates, weights):
        """
        Aggregates model updates using the pre-calculated weights.
        (This method is identical to FedAvgAggregator's aggregate_updates)
        """
        if not updates:
            return OrderedDict()

        # Initialize an empty update
        aggregated_delta = OrderedDict()

        # Get one update to initialize structure
        sample_update = next(iter(updates.values()))
        for k in sample_update:
            aggregated_delta[k] = torch.zeros_like(sample_update[k], dtype=torch.float32)

        # Perform weighted average
        for cid, delta in updates.items():
            weight = weights.get(cid, 0)
            if weight == 0:
                continue

            for k in aggregated_delta:
                if k in delta:
                    aggregated_delta[k] += delta[k].to(aggregated_delta[k].device) * weight

        return aggregated_delta

