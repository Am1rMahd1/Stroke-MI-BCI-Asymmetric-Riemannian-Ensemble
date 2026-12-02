from typing import Optional
import numpy as np
from sklearn.model_selection import StratifiedKFold
from stroke_bci.splitters.base import BaseSplitter


class IntraKFoldSplitter(BaseSplitter):
    def __init__(self, n_splits: int = 10, random_state: int = 128, shuffle: bool = False):
        self.cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )

    def get_splits(self, X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None):
        return self.cv.split(X, y)