from typing import Tuple
import numpy as np
from stroke_bci.augmentation.base import BaseAugmenter


class AdaptiveClinicalAugmenter(BaseAugmenter):
    """Time-domain pairwise trial averaging (AVG) and channel-scaled Gaussian noise (NS)."""

    def __init__(self, method_str: str = "AVG+NS", aug_factor: int = 1, noise_scale: float = 0.1, seed: int = 128):
        super().__init__(aug_factor=aug_factor, seed=seed)
        self.method_str = method_str
        self.noise_scale = noise_scale

    def augment(self, X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        np.random.seed(self.seed)
        if self.method_str == "Identity" or not self.method_str:
            return X_train, y_train

        X_aug, y_aug = [], []
        classes = np.unique(y_train)

        if "AVG" in self.method_str:
            for c in classes:
                idx = np.where(y_train == c)[0]
                for _ in range(len(idx) * self.aug_factor):
                    i1, i2 = np.random.choice(idx, 2, replace=True)
                    X_aug.append((X_train[i1] + X_train[i2]) / 2.0)
                    y_aug.append(c)

        if "NS" in self.method_str:
            std_dev = np.std(X_train, axis=(0, -1), keepdims=True)[0]
            for c in classes:
                idx = np.where(y_train == c)[0]
                for _ in range(self.aug_factor):
                    for i in idx:
                        noise = np.random.normal(0, self.noise_scale * std_dev, size=X_train[i].shape)
                        X_aug.append(X_train[i] + noise)
                        y_aug.append(c)

        if X_aug:
            X_train = np.concatenate([X_train, np.array(X_aug)], axis=0)
            y_train = np.concatenate([y_train, np.array(y_aug)], axis=0)

        return X_train, y_train