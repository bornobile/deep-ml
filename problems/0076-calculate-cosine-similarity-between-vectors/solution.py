import torch
import torch.nn.functional as F

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """
    Calculate the cosine similarity of two vectors using PyTorch.
    Args:
        v1 (torch.Tensor): 1D tensor representing the first vector.
        v2 (torch.Tensor): 1D tensor representing the second vector.
    Returns:
        float: The cosine similarity of the two vectors.
    """
    dot = torch.dot(v1,v2).item()
    norm1 = torch.sqrt(torch.sum(v1**2)).item()
    norm2 = torch.sqrt(torch.sum(v2**2)).item()

    if norm1*norm2 == 0:
        return 0.0
    else:
        return dot / (norm1*norm2)