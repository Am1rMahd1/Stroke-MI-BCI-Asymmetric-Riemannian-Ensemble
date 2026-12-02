from pathlib import Path
from typing import List, Optional, Tuple
import mne
import numpy as np
import pandas as pd
from stroke_bci.preprocessing.base import BasePreprocessor


class EEGDataPreprocessor(BasePreprocessor):
    def __init__(
            self,
            bands: List[Tuple[float, float]],
            events_path: Path,
            tmin: float = 0.5,
            tmax: float = 3.0,
    ):
        self.bands = bands
        self.events_path = Path(events_path)
        self.tmin = tmin
        self.tmax = tmax

    def process_file(
            self, edf_path: Path, chosen_channels: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, eog=["HEOL", "HEOR"], verbose=False)
        raw.rename_channels({"HEOL": "EOG1", "HEOR": "EOG2"}, verbose=False)
        raw.set_channel_types({"EOG1": "eog", "EOG2": "eog"}, verbose=False)

        if chosen_channels is not None:
            raw.pick(chosen_channels, verbose=False)
        else:
            raw.pick_types(eeg=True, verbose=False)

        try:
            raw.set_montage("standard_1005", match_case=False, verbose=False)
            raw_spatial = mne.preprocessing.compute_current_source_density(raw, verbose=False)
        except Exception:
            raw_spatial = raw.copy().set_eeg_reference(ref_channels="average", verbose=False)

        raw_spatial.resample(500, verbose=False)

        events_df = pd.read_csv(self.events_path)
        mi_df = events_df[events_df["value"] == 2]
        annotations = mne.Annotations(
            onset=mi_df["onset"] / 1000.0,
            duration=mi_df["duration"] / 1000.0,
            description=["left_hand" if r["trial_type"] == 1 else "right_hand" for _, r in mi_df.iterrows()],
        )

        fb_epochs, y_labels = [], None
        for l_freq, h_freq in self.bands:
            raw_filt = raw_spatial.copy().filter(
                l_freq=l_freq, h_freq=h_freq, method="fir", fir_design="firwin2", verbose=False
            )
            raw_filt.set_annotations(annotations, verbose=False)
            events, event_id = mne.events_from_annotations(
                raw_filt, event_id={"left_hand": 1, "right_hand": 2}, verbose=False
            )
            epochs = mne.Epochs(
                raw_filt, events, event_id=event_id, tmin=-0.5, tmax=4.0, baseline=(-0.5, 0), preload=True, verbose=False
            )
            mask = (epochs.times >= self.tmin) & (epochs.times <= self.tmax)
            fb_epochs.append(epochs.get_data(copy=False)[:, :, mask])
            if y_labels is None:
                y_labels = epochs.events[:, -1]

        return np.stack(fb_epochs, axis=1), y_labels