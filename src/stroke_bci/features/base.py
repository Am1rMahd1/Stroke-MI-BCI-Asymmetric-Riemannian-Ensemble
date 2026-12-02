from abc import ABC, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class BaseFeatureExtractor(BaseEstimator, TransformerMixin, ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        pass

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        pass