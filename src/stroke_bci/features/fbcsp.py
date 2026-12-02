from functools import partial
import numpy as np
from mne.decoding import CSP
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from stroke_bci.features.base import BaseFeatureExtractor


class StandardFBCSP(BaseFeatureExtractor):
    def __init__(self, n_bands: int, n_components: int = 4, k_features: int = 16, seed: int = 128):
        self.n_bands = n_bands
        self.n_components = n_components
        self.k_features = k_features
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.csps_ = []
        n_comp = min(self.n_components, X.shape[2])
        all_train_features = []

        for b in range(self.n_bands):
            X_band = X[:, b, :, :]
            csp = CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)
            csp.fit(X_band, y)
            self.csps_.append(csp)
            all_train_features.append(csp.transform(X_band))

        X_all = np.hstack(all_train_features)
        mi_func = partial(mutual_info_classif, random_state=self.seed)
        self.selector_ = SelectKBest(score_func=mi_func, k=min(self.k_features, X_all.shape[1]))
        self.selector_.fit(X_all, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = [self.csps_[b].transform(X[:, b, :, :]) for b in range(self.n_bands)]
        return self.selector_.transform(np.hstack(feats))