import torch

def matrixmul(a, b) -> torch.Tensor:
    """
    Multiply two matrices using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 2D tensor of shape (m, n) or a scalar tensor -1 if dimensions mismatch.
    """
    a_t = torch.as_tensor(a, dtype=torch.float)
    b_t = torch.as_tensor(b, dtype=torch.float)

    # check if both are at 2D
    if a_t.ndim != 2 and b_t.ndim != 2:
        return torch.tensor(-1)

    # check if both are compatible
    if a_t.shape[1] != b_t.shape[0]:
        return torch.tensor(-1)

    return a_t @ b_t
