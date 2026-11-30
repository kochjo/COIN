"""
Contains general utility functions for working with the data.
"""

import numpy as np
import torch


def _to_numpy(x):
    """Convert torch tensor to numpy if needed."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)
