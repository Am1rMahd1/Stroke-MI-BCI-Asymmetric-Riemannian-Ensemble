from typing import Optional
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from stroke_bci.splitters.base import BaseSplitter


class InterLOSOSplitter(BaseSplitter):
    def __init__(self):
        self.cv = LeaveOneGroupOut()

    def get_splits(self, X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None):
        if groups is None:
            raise ValueError("InterLOSOSplitter requires subject `groups` array.")
        return self.cv.split(X, y, groups)