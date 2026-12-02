from functools import partial
import numpy as np
from mne.decoding import CSP
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from stroke_bci.features.base import BaseFeatureExtractor


class ImprovedFBCSP_ASP(BaseFeatureExtractor):
    def __init__(
            self,
            n_bands: int,
            n_components: int = 4,
            n_asp_components: int = 2,
            n_particles: int = 30,
            max_iter: int = 20,
            k_features: int = 16,
            seed: int = 128,
    ):
        self.n_bands = n_bands
        self.n_components = n_components
        self.n_asp_components = n_asp_components
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.k_features = k_features
        self.seed = seed

    def _optimize_asp_filter(self, covs: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        _, n_channels, _ = covs.shape
        classes = np.unique(y)
        if len(classes) != 2:
            return rng.standard_normal((n_channels,))

        idx1, idx2 = (y == classes[0]), (y == classes[1])
        X_p = rng.standard_normal((self.n_particles, n_channels))
        X_p /= np.linalg.norm(X_p, axis=1, keepdims=True) + 1e-8
        V_p = rng.standard_normal((self.n_particles, n_channels)) * 0.1

        pbest = np.copy(X_p)
        pbest_fit = np.full(self.n_particles, -1e9)
        gbest = np.copy(X_p[0])
        gbest_fit = -1e9

        w_inertia, c1, c2 = 0.729, 1.49445, 1.49445
        for _ in range(self.max_iter):
            for i in range(self.n_particles):
                w = X_p[i]
                E = np.log(np.maximum(np.sum((covs @ w) * w, axis=1), 1e-8))
                m1, m2 = np.mean(E[idx1]), np.mean(E[idx2])
                v1, v2 = np.var(E[idx1]) + 1e-6, np.var(E[idx2]) + 1e-6
                fit_val = ((m1 - m2) ** 2) / (v1 + v2)

                if fit_val > pbest_fit[i]:
                    pbest_fit[i] = fit_val
                    pbest[i] = np.copy(w)
                if fit_val > gbest_fit:
                    gbest_fit = fit_val
                    gbest = np.copy(w)

            r1 = rng.uniform(0, 1, (self.n_particles, n_channels))
            r2 = rng.uniform(0, 1, (self.n_particles, n_channels))
            V_p = w_inertia * V_p + c1 * r1 * (pbest - X_p) + c2 * r2 * (gbest - X_p)
            X_p = X_p + V_p
            X_p /= np.linalg.norm(X_p, axis=1, keepdims=True) + 1e-8

        return gbest

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.csps_ = []
        self.asp_filters_ = []
        n_comp = min(self.n_components, X.shape[2])
        all_train_features = []

        for b in range(self.n_bands):
            X_band = X[:, b, :, :]
            csp = CSP(n_components=n_comp, reg="ledoit_wolf", log=True, norm_trace=False)
            csp.fit(X_band, y)
            self.csps_.append(csp)
            feat_csp = csp.transform(X_band)

            covs = np.matmul(X_band, X_band.transpose(0, 2, 1)) / X_band.shape[-1]
            band_filters, feat_asp_list = [], []
            for c_idx in range(self.n_asp_components):
                w_best = self._optimize_asp_filter(covs, y, seed=self.seed + b * 10 + c_idx)
                band_filters.append(w_best)
                E = np.log(np.maximum(np.sum((covs @ w_best) * w_best, axis=1), 1e-8))
                feat_asp_list.append(E.reshape(-1, 1))

            self.asp_filters_.append(band_filters)
            all_train_features.append(np.hstack([feat_csp] + feat_asp_list))

        X_all = np.hstack(all_train_features)
        mi_func = partial(mutual_info_classif, random_state=self.seed)
        self.selector_ = SelectKBest(score_func=mi_func, k=min(self.k_features, X_all.shape[1]))
        self.selector_.fit(X_all, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        all_features = []
        for b in range(self.n_bands):
            X_band = X[:, b, :, :]
            feat_csp = self.csps_[b].transform(X_band)
            covs = np.matmul(X_band, X_band.transpose(0, 2, 1)) / X_band.shape[-1]

            feat_asp_list = [
                np.log(np.maximum(np.sum((covs @ w) * w, axis=1), 1e-8)).reshape(-1, 1)
                for w in self.asp_filters_[b]
            ]
            all_features.append(np.hstack([feat_csp] + feat_asp_list))

        return self.selector_.transform(np.hstack(all_features))