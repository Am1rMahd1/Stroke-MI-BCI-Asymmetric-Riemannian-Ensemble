import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from stroke_bci.features.base import BaseFeatureExtractor


class StandardFBRiemann(BaseFeatureExtractor):
    def __init__(self, n_bands: int, estimator: str = "lwf", metric: str = "riemann"):
        self.n_bands = n_bands
        self.estimator = estimator
        self.metric = metric

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.covs_, self.ts_ = [], []
        for b in range(self.n_bands):
            cov = Covariances(estimator=self.estimator)
            ts = TangentSpace(metric=self.metric)
            ts.fit(cov.fit_transform(X[:, b, :, :]), y)
            self.covs_.append(cov)
            self.ts_.append(ts)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = [self.ts_[b].transform(self.covs_[b].transform(X[:, b, :, :])) for b in range(self.n_bands)]
        return np.hstack(feats)