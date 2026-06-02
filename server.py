"""Flower server strategy configuration and metric aggregation helpers.

This module provides standard or custom federated aggregation strategies
using Flower (flwr), including weighted average helpers for client metrics.
"""

from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple, Union

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import ProteinLSTM, evaluate as eval_fn


def weighted_average(
    metrics: List[Tuple[int, Dict[str, Union[bool, bytes, float, int, str]]]]
) -> Dict[str, Union[bool, bytes, float, int, str]]:
    """Aggregates metrics by computing the weighted average.

    Args:
        metrics: List of tuples containing the number of examples and metrics.

    Returns:
        Dict containing aggregated accuracy and other float metrics.
    """
    total_examples = sum([num_examples for num_examples, _ in metrics])
    if total_examples == 0:
        return {}

    aggregated_metrics: Dict[str, Union[bool, bytes, float, int, str]] = {}

    # Gather all numerical metrics to aggregate
    all_keys = set()
    for _, m in metrics:
        all_keys.update(m.keys())

    for key in all_keys:
        # Check if values are numerical
        is_numeric = all(isinstance(m.get(key), (int, float)) for _, m in metrics)
        if is_numeric:
            weighted_sum = sum(
                num_examples * float(m[key]) for num_examples, m in metrics if key in m
            )
            aggregated_metrics[key] = weighted_sum / total_examples

    return aggregated_metrics


def get_evaluate_fn(
    model: ProteinLSTM, val_loader: DataLoader, device: torch.device
) -> Callable[
    [int, List[torch.Tensor], Dict[str, Union[bool, bytes, float, int, str]]],
    Optional[Tuple[float, Dict[str, Union[bool, bytes, float, int, str]]]],
]:
    """Generates a centralized evaluation function for the server strategy.

    Args:
        model: The global ProteinLSTM model.
        val_loader: Centralized validation DataLoader.
        device: Device to perform evaluation on.

    Returns:
        An evaluation function suitable for flwr strategies.
    """
    criterion = nn.CrossEntropyLoss()

    def evaluate(
        server_round: int,
        parameters: List[torch.Tensor],
        config: Dict[str, Union[bool, bytes, float, int, str]],
    ) -> Optional[Tuple[float, Dict[str, Union[bool, bytes, float, int, str]]]]:
        """Performs centralized validation on the global model parameters."""
        # Update global model parameters
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        model.load_state_dict(state_dict, strict=True)

        avg_loss, avg_acc = eval_fn(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        return avg_loss, {"accuracy": avg_acc}

    return evaluate


def get_strategy(
    fraction_fit: float = 1.0,
    fraction_evaluate: float = 1.0,
    min_fit_clients: int = 2,
    min_evaluate_clients: int = 2,
    min_available_clients: int = 2,
    evaluate_fn: Optional[
        Callable[
            [int, List[torch.Tensor], Dict[str, Union[bool, bytes, float, int, str]]],
            Optional[Tuple[float, Dict[str, Union[bool, bytes, float, int, str]]]],
        ]
    ] = None,
) -> fl.server.strategy.FedAvg:
    """Creates a FedAvg strategy configured with custom metrics aggregation.

    Args:
        fraction_fit: Fraction of clients selected for training.
        fraction_evaluate: Fraction of clients selected for evaluation.
        min_fit_clients: Minimum number of clients to train on.
        min_evaluate_clients: Minimum number of clients to evaluate on.
        min_available_clients: Minimum number of clients active in the system.
        evaluate_fn: Optional centralized evaluation function.

    Returns:
        An initialized FedAvg strategy.
    """
    return fl.server.strategy.FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients,
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
