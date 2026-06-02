"""Main script to run the federated learning simulation using Flower.

This script loads the protein sequences dataset, partitions it among clients,
sets up the model, strategy, and starts the federated learning simulation.
"""

import flwr as fl
import torch

from client import ProteinClient
from data_loader import get_client_loaders
from model import ProteinLSTM
from server import get_evaluate_fn, get_strategy


def main() -> None:
    """Coordinates the federated learning simulation."""
    # 1. Define simulation parameters
    num_clients = 5
    num_rounds = 3
    batch_size = 16
    window_size = 10
    epochs_per_round = 1
    learning_rate = 0.001

    # 2. Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. Load and partition data
    print("Loading and partitioning data...")
    client_loaders, val_loader = get_client_loaders(
        num_clients=num_clients,
        batch_size=batch_size,
        window_size=window_size,
    )
    print(
        f"Partitioned data into {num_clients} clients. "
        f"Validation loader has {len(val_loader.dataset)} samples."
    )

    # 4. Initialize global model for centralized evaluation
    global_model = ProteinLSTM().to(device)

    # 5. Get centralized evaluation function
    evaluate_fn = get_evaluate_fn(global_model, val_loader, device)

    # 6. Define the strategy
    strategy = get_strategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        evaluate_fn=evaluate_fn,
    )

    # 7. Define client_fn
    def client_fn(cid: str) -> fl.client.Client:
        """Instantiates and returns a ProteinClient for a given client ID."""
        client_idx = int(cid)
        local_model = ProteinLSTM().to(device)
        return ProteinClient(
            model=local_model,
            train_loader=client_loaders[client_idx],
            val_loader=val_loader,
            device=device,
            epochs=epochs_per_round,
            lr=learning_rate,
        ).to_client()

    # 8. Define client resources
    client_resources = {"num_cpus": 1, "num_gpus": 0.0}
    if device.type == "cuda":
        client_resources["num_gpus"] = 1.0 / num_clients

    # 9. Start Flower simulation
    print("Starting Flower simulation...")
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources=client_resources,
    )
    print("Federated learning simulation completed successfully!")


if __name__ == "__main__":
    main()
