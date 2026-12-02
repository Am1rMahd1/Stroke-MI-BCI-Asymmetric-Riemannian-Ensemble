from typing import Any, List, Optional
import pandas as pd
from stroke_bci.routing.base import BaseChannelSelector


class ClinicalChannelSelector(BaseChannelSelector):
    BASE_CHANNELS: List[str] = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]
    BRAINSTEM_CHANNELS: List[str] = ["FCz", "C3", "Cz", "C4", "CPz"]

    @staticmethod
    def is_brainstem_or_cerebellar(location_str: Any) -> bool:
        if pd.isna(location_str) or not isinstance(location_str, str):
            return False
        loc = location_str.lower()
        return any(k in loc for k in ("pons", "medulla", "cerebell"))

    def get_channels(self, mode: str, location: Any = None, paralysis_side: Any = None) -> Optional[List[str]]:
        if mode == "all":
            return None
        if mode == "base":
            return self.BASE_CHANNELS.copy()
        if mode == "smart":
            return self.get_smart_channels(location, paralysis_side)
        raise ValueError(f"Unsupported channel mode: '{mode}'")

    @classmethod
    def get_smart_channels(cls, location_str: Any, paralysis_side: Any) -> List[str]:
        if pd.isna(location_str) or not isinstance(location_str, str):
            return cls.BASE_CHANNELS.copy()
        if cls.is_brainstem_or_cerebellar(location_str):
            return cls.BRAINSTEM_CHANNELS.copy()

        loc = location_str.lower()
        p_side = str(paralysis_side).lower() if not pd.isna(paralysis_side) else ""
        smart = cls.BASE_CHANNELS.copy()

        if "left" in loc or "right" in p_side:
            if any(k in loc for k in ("frontal", "cortex", "radiata", "capsule", "parietal", "semiovale")):
                smart += ["F3", "Fz", "P3", "Pz"]

        if "right" in loc or "left" in p_side:
            if any(k in loc for k in ("frontal", "cortex", "radiata", "capsule", "parietal", "occipital", "semiovale")):
                smart += ["F4", "Fz", "P4", "Pz"]

        return sorted(list(set(smart)))