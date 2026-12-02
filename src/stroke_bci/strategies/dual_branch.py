import time
from typing import Callable
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from stroke_bci.features.fbcsp_asp import ImprovedFBCSP_ASP
from stroke_bci.features.fbriemann import StandardFBRiemann
from stroke_bci.strategies.base import BaseAblationStrategy
from stroke_bci.strategies.single_branch import default_slda


class DualBranchEnsembleStrategy(BaseAblationStrategy):
    def __init__(
            self,
            name: str,
            channel_mode: str,
            aug_euclidean: bool = True,
            aug_riemann: bool = False,
            clf_fn: Callable[[], BaseEstimator] = default_slda,
            seed: int = 128,
    ):
        super().__init__(name=name, channel_mode=channel_mode)
        self.aug_euclidean = aug_euclidean
        self.aug_riemann = aug_riemann
        self.clf_fn = clf_fn
        self.seed = seed

    def fit_predict(self, X_tr, y_tr, X_tr_aug, y_tr_aug, X_te, n_bands) -> np.ndarray:
        pipe_euc = Pipeline([
            ("fbcsp", ImprovedFBCSP_ASP(n_bands=n_bands, seed=self.seed)),
            ("scaler", StandardScaler()),
            ("clf", self.clf_fn()),
        ])
        pipe_riem = Pipeline([
            ("fbriemann", StandardFBRiemann(n_bands=n_bands)),
            ("scaler", StandardScaler()),
            ("clf", self.clf_fn()),
        ])

        X_euc, y_euc = (X_tr_aug, y_tr_aug) if self.aug_euclidean else (X_tr, y_tr)
        X_riem, y_riem = (X_tr_aug, y_tr_aug) if self.aug_riemann else (X_tr, y_tr)

        t0 = time.perf_counter()
        pipe_euc.fit(X_euc, y_euc)
        pipe_riem.fit(X_riem, y_riem)
        self.last_train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        mean_proba = 0.5 * pipe_euc.predict_proba(X_te) + 0.5 * pipe_riem.predict_proba(X_te)
        preds = pipe_euc.classes_[np.argmax(mean_proba, axis=1)]
        self.last_infer_time_ms = ((time.perf_counter() - t1) / X_te.shape[0]) * 1000.0
        return preds