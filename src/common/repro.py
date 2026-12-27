"""Global reproducibility and random-seed utilities shared across all tracks.

Pins Python hash randomization, ``random``, ``numpy``, and ``torch`` (CPU/CUDA)
when available so both Zero-GPU analysis pipelines and GPU inference runs share
a single deterministic seed contract (default ``seed=42``).
"""

from __future__ import annotations

import os
import random

DEFAULT_SEED = 42


def set_global_seed(seed: int = DEFAULT_SEED, deterministic: bool = False) -> int:
    """Fix random seeds across standard library and available ML backends.

    Args:
        seed: Non-negative integer seed value.
        deterministic: When True and PyTorch is installed, also enable
            deterministic cuDNN execution.

    Returns:
        The integer seed applied.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
