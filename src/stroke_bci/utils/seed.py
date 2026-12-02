import os
import random
import numpy as np


def set_seeds(seed: int = 128) -> None:
    """Fix global random seeds for deterministic reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)