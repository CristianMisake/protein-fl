"""
Data loader and preprocessing module for protein sequences from RCSB PDB.
"""

import os
import json
import random
from typing import List, Tuple, Dict
import requests
import torch
from torch.utils.data import Dataset, DataLoader

# Standard 20 amino acids mapped to integers 1-20 (0 reserved for padding)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: Dict[str, int] = {aa: idx + 1 for idx, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA: Dict[int, str] = {idx: aa for aa, idx in AA_TO_IDX.items()}

# Cache file name in the same directory
CACHE_FILE = os.path.join(os.path.dirname(__file__), "protein_sequences.json")


def fetch_pdb_ids(limit: int = 100) -> List[str]:
    """
    Query the RCSB PDB Search API to find the first entry IDs.
    
    Args:
        limit: The number of PDB IDs to retrieve (50-100).
        
    Returns:
        A list of PDB entry IDs.
    """
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "greater",
                "value": 0
            }
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {
                "start": 0,
                "rows": limit
            }
        }
    }
    
    response = requests.post(url, json=query)
    response.raise_for_status()
    data = response.json()
    return [doc["identifier"] for doc in data.get("result_set", [])]


def download_fasta(pdb_id: str) -> str:
    """
    Download the FASTA sequence for a given PDB ID.
    
    Args:
        pdb_id: The PDB entry ID.
        
    Returns:
        The FASTA text content.
    """
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id}/download"
    response = requests.get(url)
    response.raise_for_status()
    return response.text


def parse_fasta(fasta_text: str) -> List[str]:
    """
    Parse a FASTA file and extract individual sequences.
    
    Args:
        fasta_text: Raw FASTA string.
        
    Returns:
        List of raw sequence strings.
    """
    sequences = []
    current_seq_chars = []
    
    for line in fasta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_seq_chars:
                sequences.append("".join(current_seq_chars))
                current_seq_chars = []
        else:
            current_seq_chars.append(line.upper())
            
    if current_seq_chars:
        sequences.append("".join(current_seq_chars))
        
    return sequences


def clean_and_tokenize(sequence: str, min_len: int = 50) -> List[int]:
    """
    Filter sequence and map standard amino acids to integers 1-20.
    Returns empty list if the sequence is invalid or too short.
    
    Args:
        sequence: Raw amino acid sequence string.
        min_len: Minimum allowed length of the sequence.
        
    Returns:
        List of integer tokens.
    """
    if len(sequence) < min_len:
        return []
    
    # Check that all characters are in the standard 20 amino acids
    tokenized = []
    for char in sequence:
        if char not in AA_TO_IDX:
            return []  # Filter out if contains non-standard amino acids
        tokenized.append(AA_TO_IDX[char])
        
    return tokenized


def get_or_download_dataset(num_structures: int = 100, min_len: int = 50) -> List[List[int]]:
    """
    Fetch PDB IDs, download FASTAs, clean/tokenize them, and return.
    Uses local cache if available.
    
    Args:
        num_structures: Number of structure entry IDs to search and download.
        min_len: Minimum length of sequences to keep.
        
    Returns:
        List of tokenized sequences (lists of integers).
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Failed to read cache file {CACHE_FILE}: {e}. Re-downloading...")

    print(f"Querying RCSB PDB for first {num_structures} entries...")
    pdb_ids = fetch_pdb_ids(limit=num_structures)
    
    tokenized_sequences = []
    for pdb_id in pdb_ids:
        try:
            fasta_text = download_fasta(pdb_id)
            raw_seqs = parse_fasta(fasta_text)
            for seq in raw_seqs:
                tokens = clean_and_tokenize(seq, min_len=min_len)
                if tokens:
                    tokenized_sequences.append(tokens)
        except Exception as e:
            print(f"Failed to download/process PDB ID {pdb_id}: {e}")
            
    # Cache the results
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(tokenized_sequences, f)
    except Exception as e:
        print(f"Failed to write cache to {CACHE_FILE}: {e}")
        
    return tokenized_sequences


class ProteinWindowDataset(Dataset):
    """
    A PyTorch Dataset that returns (input_sequence, target_amino_acid) for a sliding window.
    """
    def __init__(self, tokenized_sequences: List[List[int]], window_size: int):
        """
        Args:
            tokenized_sequences: List of tokenized sequences.
            window_size: Length of the sliding window.
        """
        self.window_size = window_size
        self.inputs: List[List[int]] = []
        self.targets: List[int] = []
        
        for seq in tokenized_sequences:
            if len(seq) > window_size:
                for i in range(len(seq) - window_size):
                    self.inputs.append(seq[i : i + window_size])
                    self.targets.append(seq[i + window_size])
                    
        # Convert list of lists to PyTorch Tensors
        if self.inputs:
            self.inputs_tensor = torch.tensor(self.inputs, dtype=torch.long)
            self.targets_tensor = torch.tensor(self.targets, dtype=torch.long)
        else:
            self.inputs_tensor = torch.empty((0, window_size), dtype=torch.long)
            self.targets_tensor = torch.empty((0,), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.inputs_tensor)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs_tensor[idx], self.targets_tensor[idx]


def get_client_loaders(
    num_clients: int,
    batch_size: int,
    window_size: int,
    val_split: float = 0.2,
    seed: int = 42
) -> Tuple[List[DataLoader], DataLoader]:
    """
    Partition the sequences across num_clients and return DataLoaders.
    
    Args:
        num_clients: Number of clients.
        batch_size: Batch size for DataLoaders.
        window_size: Window size for input sequences.
        val_split: Fraction of sequences kept for validation.
        seed: Random seed for partition reproducibility.
        
    Returns:
        A tuple of (client_loaders, validation_loader).
    """
    # Fix the seed for deterministic split/shuffling
    random.seed(seed)
    torch.manual_seed(seed)
    
    # Load all standard sequences
    sequences = get_or_download_dataset()
    
    # Shuffle sequences
    random.shuffle(sequences)
    
    # Partition into Train vs Validation sequences
    val_count = max(1, int(len(sequences) * val_split))
    val_seqs = sequences[:val_count]
    train_seqs = sequences[val_count:]
    
    # Simple IID partition across clients
    client_sequences: List[List[List[int]]] = [[] for _ in range(num_clients)]
    for idx, seq in enumerate(train_seqs):
        client_sequences[idx % num_clients].append(seq)
        
    # Build DataLoaders
    client_loaders = []
    for client_seqs in client_sequences:
        client_dataset = ProteinWindowDataset(client_seqs, window_size=window_size)
        loader = DataLoader(client_dataset, batch_size=batch_size, shuffle=True)
        client_loaders.append(loader)
        
    val_dataset = ProteinWindowDataset(val_seqs, window_size=window_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return client_loaders, val_loader


if __name__ == "__main__":
    # Test script execution
    print("Testing get_client_loaders...")
    cls, val = get_client_loaders(num_clients=3, batch_size=32, window_size=10)
    print(f"Created {len(cls)} client loaders and 1 validation loader.")
    for i, loader in enumerate(cls):
        print(f"Client {i} has {len(loader.dataset)} samples.")
    print(f"Validation loader has {len(val.dataset)} samples.")
    if len(val.dataset) > 0:
        x, y = next(iter(val))
        print("Sample batch inputs shape:", x.shape)
        print("Sample batch targets shape:", y.shape)
