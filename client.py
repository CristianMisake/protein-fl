"""Flower client implementation for protein sequence next-amino-acid prediction.

This module contains the `ProteinClient` class, which interacts with the Flower
framework to perform local training and evaluation.
"""

from collections import OrderedDict
from typing import Dict, List, Tuple, Union

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import ProteinLSTM, train_epoch, evaluate as eval_fn


class ProteinClient(fl.client.NumPyClient):
    """Flower NumPyClient subclass for next-amino-acid prediction training."""

    def __init__(
        self,
        model: ProteinLSTM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        epochs: int = 1,
        lr: float = 0.001,
    ):
        """Initializes the client.

        Args:
            model: The PyTorch neural network model (ProteinLSTM).
            train_loader: DataLoader for local training data.
            val_loader: DataLoader for local validation data.
            device: Device to train/evaluate on (CPU or CUDA).
            epochs: Number of local training epochs per round.
            lr: Learning rate for local optimizer.
        """
        super().__init__()
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config: Dict[str, Union[bool, bytes, float, int, str]]) -> List[torch.Tensor]:
        """Returns the parameters of the local model."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[torch.Tensor]) -> None:
        """Sets the parameters of the local model."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self,
        parameters: List[torch.Tensor],
        config: Dict[str, Union[bool, bytes, float, int, str]],
    ) -> Tuple[List[torch.Tensor], int, Dict[str, Union[bool, bytes, float, int, str]]]:
        """Trains the model on local training data."""
        self.set_parameters(parameters)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        epochs = int(config.get("epochs", self.epochs))

        avg_loss = 0.0
        avg_acc = 0.0
        for _ in range(epochs):
            avg_loss, avg_acc = train_epoch(
                model=self.model,
                dataloader=self.train_loader,
                optimizer=optimizer,
                criterion=self.criterion,
                device=self.device,
            )

        num_examples = len(self.train_loader.dataset)
        metrics = {"loss": avg_loss, "accuracy": avg_acc}
        return self.get_parameters(config={}), num_examples, metrics

    def evaluate(
        self,
        parameters: List[torch.Tensor],
        config: Dict[str, Union[bool, bytes, float, int, str]],
    ) -> Tuple[float, int, Dict[str, Union[bool, bytes, float, int, str]]]:
        """Evaluates the model on local validation/test data."""
        self.set_parameters(parameters)
        avg_loss, avg_acc = eval_fn(
            model=self.model,
            dataloader=self.val_loader,
            criterion=self.criterion,
            device=self.device,
        )
        num_examples = len(self.val_loader.dataset)
        metrics = {"accuracy": avg_acc}
        return avg_loss, num_examples, metrics
