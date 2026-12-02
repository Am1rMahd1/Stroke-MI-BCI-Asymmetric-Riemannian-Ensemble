from abc import ABC, abstractmethod
from typing import Iterator, Optional, Tuple
import numpy as np


class BaseSplitter(ABC):
    """Abstract interface for cross-validation data splitters."""

    @abstractmethod
    def get_splits(
            self,
            X: np.ndarray,
            y: np.ndarray,
            groups: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) index arrays."""