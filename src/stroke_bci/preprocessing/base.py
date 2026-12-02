from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np


class BasePreprocessor(ABC):
    @abstractmethod
    def process_file(
            self, edf_path: Path, chosen_channels: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (X_fb, y_labels) where X_fb has shape (n_trials, n_bands, n_channels, n_times)."""