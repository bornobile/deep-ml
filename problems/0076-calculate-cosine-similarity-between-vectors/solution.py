import numpy as np

def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The cosine_similarity of the two vectors.
    """
    dot = np.dot(v1,v2)
    norm1 = np.sqrt(np.sum(v1**2))
    norm2 = np.sqrt(np.sum(v2**2))

    return dot / (norm1*norm2)