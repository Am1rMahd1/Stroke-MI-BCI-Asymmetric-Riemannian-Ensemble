from stroke_bci.splitters.base import BaseSplitter
from stroke_bci.splitters.intra_kfold import IntraKFoldSplitter
from stroke_bci.splitters.intra_shuffle import IntraShuffleSplitter
from stroke_bci.splitters.inter_loso import InterLOSOSplitter
from stroke_bci.splitters.inter_group_shuffle import InterGroupShuffleSplitter


class SplitterFactory:
    @staticmethod
    def create(name: str, n_splits: int = 10, train_size: float = 0.6, seed: int = 128) -> BaseSplitter:
        key = name.lower()
        if key == "intra_shuffle":
            return IntraShuffleSplitter(n_splits=n_splits, train_size=train_size, random_state=seed)
        if key == "intra_kfold":
            return IntraKFoldSplitter(n_splits=n_splits, random_state=seed, shuffle=False)
        if key == "inter_loso":
            return InterLOSOSplitter()
        if key == "inter_group_shuffle":
            return InterGroupShuffleSplitter(n_splits=n_splits, train_size=train_size, random_state=seed)
        raise ValueError(f"Unknown splitter: '{name}'")