from typing import Tuple
import numpy as np
from stroke_bci.augmentation.base import BaseAugmenter


class IdentityAugmenter(BaseAugmenter):
    """No-op augmenter used for brainstem/cerebellar patients."""

    def augment(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        np.random.seed(self.seed)
        return X, y