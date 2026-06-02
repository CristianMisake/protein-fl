"""Protein sequence model and helper functions for next-amino-acid prediction.

This module defines a PyTorch neural network model (ProteinLSTM) and training/evaluation
helper functions suitable for predicting the next amino acid in a sequence.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class ProteinLSTM(nn.Module):
    """LSTM-based model for next-amino-acid prediction on tokenized protein sequences."""

    def __init__(
        self,
        vocab_size: int = 21,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        """Initializes the ProteinLSTM model.

        Args:
            vocab_size: Size of the vocabulary (default 21: 20 standard amino acids + 1 padding/unknown).
            embedding_dim: Dimension of embedding vectors.
            hidden_dim: Number of features in the LSTM hidden state.
            num_layers: Number of recurrent layers.
            dropout: If non-zero, introduces a Dropout layer on the outputs of each LSTM layer
                except the last layer, with dropout probability equal to dropout.
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            x: Tensor of shape [batch_size, window_size] containing token IDs.

        Returns:
            Logits tensor of shape [batch_size, window_size, vocab_size].
        """
        embedded = self.embedding(x)  # Shape: [batch_size, window_size, embedding_dim]
        out, _ = self.lstm(embedded)   # Shape: [batch_size, window_size, hidden_dim]
        logits = self.fc(out)          # Shape: [batch_size, window_size, vocab_size]
        return logits


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Trains the model for one epoch.

    Args:
        model: The PyTorch neural network module to train.
        dataloader: The DataLoader providing training batches.
        optimizer: The PyTorch optimizer.
        criterion: The loss function (e.g., nn.CrossEntropyLoss).
        device: The device to run computations on (cpu or cuda).

    Returns:
        A tuple of (average_loss, average_accuracy).
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    ignore_idx = getattr(criterion, "ignore_index", -100)

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)

        if targets.dim() == 2:
            # Sequence-to-sequence next-token prediction
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            preds = logits.argmax(dim=-1)
            mask = targets != ignore_idx
            correct = (preds[mask] == targets[mask]).sum().item()
            samples = mask.sum().item()
        else:
            # Last-token prediction only (targets.dim() == 1)
            last_logits = logits[:, -1, :]
            loss = criterion(last_logits, targets)
            preds = last_logits.argmax(dim=-1)
            correct = (preds == targets).sum().item()
            samples = targets.numel()

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        total_correct += correct
        total_samples += samples

    avg_loss = total_loss / len(dataloader.dataset)
    avg_acc = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, avg_acc


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluates the model.

    Args:
        model: The PyTorch neural network module to evaluate.
        dataloader: The DataLoader providing validation/test batches.
        criterion: The loss function (e.g., nn.CrossEntropyLoss).
        device: The device to run computations on (cpu or cuda).

    Returns:
        A tuple of (average_loss, average_accuracy).
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    ignore_idx = getattr(criterion, "ignore_index", -100)

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)

            if targets.dim() == 2:
                # Sequence-to-sequence next-token prediction
                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                preds = logits.argmax(dim=-1)
                mask = targets != ignore_idx
                correct = (preds[mask] == targets[mask]).sum().item()
                samples = mask.sum().item()
            else:
                # Last-token prediction only (targets.dim() == 1)
                last_logits = logits[:, -1, :]
                loss = criterion(last_logits, targets)
                preds = last_logits.argmax(dim=-1)
                correct = (preds == targets).sum().item()
                samples = targets.numel()

            total_loss += loss.item() * inputs.size(0)
            total_correct += correct
            total_samples += samples

    avg_loss = total_loss / len(dataloader.dataset)
    avg_acc = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, avg_acc
