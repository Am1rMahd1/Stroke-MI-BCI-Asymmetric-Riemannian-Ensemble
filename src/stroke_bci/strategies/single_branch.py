import time
from typing import Callable
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from stroke_bci.strategies.base import BaseAblationStrategy


def default_slda() -> BaseEstimator:
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


class SingleBranchStrategy(BaseAblationStrategy):
    def __init__(
            self,
            name: str,
            channel_mode: str,
            extractor_fn: Callable[[int], BaseEstimator],
            use_aug: bool = False,
            clf_fn: Callable[[], BaseEstimator] = default_slda,
    ):
        super().__init__(name=name, channel_mode=channel_mode)
        self.extractor_fn = extractor_fn
        self.use_aug = use_aug
        self.clf_fn = clf_fn

    def fit_predict(self, X_tr, y_tr, X_tr_aug, y_tr_aug, X_te, n_bands) -> np.ndarray:
        X_fit, y_fit = (X_tr_aug, y_tr_aug) if self.use_aug else (X_tr, y_tr)
        pipe = Pipeline([
            ("features", self.extractor_fn(n_bands)),
            ("scaler", StandardScaler()),
            ("clf", self.clf_fn()),
        ])

        t0 = time.perf_counter()
        pipe.fit(X_fit, y_fit)
        self.last_train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = pipe.predict(X_te)
        self.last_infer_time_ms = ((time.perf_counter() - t1) / X_te.shape[0]) * 1000.0
        return preds