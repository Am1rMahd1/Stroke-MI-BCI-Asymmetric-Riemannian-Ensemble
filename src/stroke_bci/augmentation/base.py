from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class BaseAugmenter(ABC):
    """Abstract interface for in-fold EEG data augmentation."""

    def __init__(self, aug_factor: int = 1, seed: int = 128):
        self.aug_factor = aug_factor
        self.seed = seed

    @abstractmethod
    def augment(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pass