from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from stroke_bci.augmentation.factory import AugmenterFactory
from stroke_bci.evaluation.metrics import METRIC_NAMES, compute_fold_metrics
from stroke_bci.preprocessing.base import BasePreprocessor
from stroke_bci.routing.base import BaseChannelSelector
from stroke_bci.splitters.base import BaseSplitter
from stroke_bci.strategies.base import BaseAblationStrategy


class AblationRunner:
    """Orchestrates strictly leak-free within-subject cross-validation via dependency injection."""

    def __init__(
            self,
            preprocessor: BasePreprocessor,
            channel_selector: BaseChannelSelector,
            splitter: BaseSplitter,
            strategies: List[BaseAblationStrategy],
            n_bands: int,
            seed: int = 128,
    ):
        self.preprocessor = preprocessor
        self.channel_selector = channel_selector
        self.splitter = splitter
        self.strategies = strategies
        self.n_bands = n_bands
        self.seed = seed

    def run(self, data_dir: Path, participants_csv: Path, output_csv: Path) -> pd.DataFrame:
        df_part = pd.read_csv(participants_csv)
        id_col = next((c for c in df_part.columns if "id" in c.lower() or "sub" in c.lower()), df_part.columns[0])
        loc_col = next((c for c in df_part.columns if any(k in c.lower() for k in ("location", "lesion", "stroke", "description"))), df_part.columns[7])
        para_col = next((c for c in df_part.columns if "paralysis" in c.lower() or "side" in c.lower()), None)

        needed_modes = {s.channel_mode for s in self.strategies}
        all_cols = [f"{s.name}_{m}" for s in self.strategies for m in METRIC_NAMES]
        master: Dict[str, List] = {"Subject": [], **{c: [] for c in all_cols}}

        for sub_num in range(1, 51):
            sub_label = f"sub-{sub_num:02d}"
            row = df_part[df_part[id_col].astype(str).str.contains(sub_label, case=False, na=False)]
            stroke_loc = row[loc_col].values[0] if not row.empty else "Unknown"
            p_side = row[para_col].values[0] if (not row.empty and para_col) else "Unknown"

            edf_path = data_dir / sub_label / "eeg" / f"{sub_label}_task-motor-imagery_eeg.edf"
            if not edf_path.exists():
                print(f"[WARNING] Missing EDF: {edf_path}")
                master["Subject"].append(sub_label)
                for c in all_cols:
                    master[c].append(np.nan)
                continue

            try:
                mode_data, y_labels = {}, None
                for mode in needed_modes:
                    ch = self.channel_selector.get_channels(mode, stroke_loc, p_side)
                    X_fb, y_sub = self.preprocessor.process_file(edf_path, chosen_channels=ch)
                    mode_data[mode] = X_fb
                    if y_labels is None:
                        y_labels = y_sub

                ref_X = next(iter(mode_data.values()))
                splits = list(self.splitter.get_splits(ref_X, y_labels))
                augmenter = AugmenterFactory.for_lesion(stroke_loc, seed=self.seed)

                fold_scores = {s.name: {m: [] for m in METRIC_NAMES} for s in self.strategies}

                for tr_idx, te_idx in splits:
                    y_tr, y_te = y_labels[tr_idx], y_labels[te_idx]
                    fold_cache = {}
                    for mode, X_fb in mode_data.items():
                        X_tr, X_te = X_fb[tr_idx], X_fb[te_idx]
                        X_tr_aug, y_tr_aug = augmenter.augment(X_tr, y_tr)
                        fold_cache[mode] = (X_tr, y_tr, X_tr_aug, y_tr_aug, X_te)

                    for strat in self.strategies:
                        X_tr_u, y_tr_u, X_tr_aug_u, y_tr_aug_u, X_te_u = fold_cache[strat.channel_mode]
                        preds = strat.fit_predict(X_tr_u, y_tr_u, X_tr_aug_u, y_tr_aug_u, X_te_u, self.n_bands)
                        scores = compute_fold_metrics(y_te, preds, strat.last_train_time, strat.last_infer_time_ms)
                        for m, val in scores.items():
                            fold_scores[strat.name][m].append(val)

                master["Subject"].append(sub_label)
                for strat in self.strategies:
                    for m in METRIC_NAMES:
                        master[f"{strat.name}_{m}"].append(float(np.mean(fold_scores[strat.name][m])))
                    print(f"{sub_label} | {strat.name:<38} | Acc: {np.mean(fold_scores[strat.name]['Acc']):.2%}")

            except Exception as exc:
                print(f"[ERROR] {sub_label}: {exc}")
                master["Subject"].append(sub_label)
                for c in all_cols:
                    master[c].append(np.nan)

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df_res = pd.DataFrame(master)
        df_res.to_csv(output_csv, index=False)
        return df_res