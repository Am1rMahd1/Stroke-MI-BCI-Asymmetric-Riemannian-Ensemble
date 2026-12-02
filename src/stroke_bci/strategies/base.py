from abc import ABC, abstractmethod
import numpy as np


class BaseAblationStrategy(ABC):
    def __init__(self, name: str, channel_mode: str):
        self.name = name
        self.channel_mode = channel_mode
        self.last_train_time: float = 0.0
        self.last_infer_time_ms: float = 0.0

    @abstractmethod
    def fit_predict(
            self,
            X_tr: np.ndarray,
            y_tr: np.ndarray,
            X_tr_aug: np.ndarray,
            y_tr_aug: np.ndarray,
            X_te: np.ndarray,
            n_bands: int,
    ) -> np.ndarray:
        pass