from typing import Optional
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from stroke_bci.splitters.base import BaseSplitter


class IntraShuffleSplitter(BaseSplitter):
    def __init__(self, n_splits: int = 10, train_size: float = 0.6, random_state: int = 128):
        self.cv = StratifiedShuffleSplit(
            n_splits=n_splits,
            train_size=train_size,
            random_state=random_state,
        )

    def get_splits(self, X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None):
        return self.cv.split(X, y)