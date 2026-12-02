from typing import Any
from stroke_bci.augmentation.base import BaseAugmenter
from stroke_bci.augmentation.identity import IdentityAugmenter
from stroke_bci.augmentation.time_domain import AdaptiveClinicalAugmenter
from stroke_bci.routing.clinical_selector import ClinicalChannelSelector


class AugmenterFactory:
    @staticmethod
    def for_lesion(location_str: Any, seed: int = 128) -> BaseAugmenter:
        if ClinicalChannelSelector.is_brainstem_or_cerebellar(location_str):
            return IdentityAugmenter(aug_factor=2, seed=seed)
        return AdaptiveClinicalAugmenter(method_str="AVG+NS", aug_factor=1, seed=seed)