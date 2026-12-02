from typing import Dict, List, Optional
from stroke_bci.features.fbcsp import StandardFBCSP
from stroke_bci.features.fbcsp_asp import ImprovedFBCSP_ASP
from stroke_bci.features.fbriemann import StandardFBRiemann
from stroke_bci.strategies.base import BaseAblationStrategy
from stroke_bci.strategies.single_branch import SingleBranchStrategy
from stroke_bci.strategies.dual_branch import DualBranchEnsembleStrategy


class StrategyRegistry:
    @staticmethod
    def build(stages: Optional[List[int]] = None, seed: int = 128) -> List[BaseAblationStrategy]:
        catalog: Dict[int, BaseAblationStrategy] = {
            0: SingleBranchStrategy("0_Naive_FBCSP (All Ch, No Aug)", "all", lambda b: StandardFBCSP(b, seed=seed)),
            1: SingleBranchStrategy("1_Base_FBCSP (Base 9 Ch, No Aug)", "base", lambda b: StandardFBCSP(b, seed=seed)),
            2: SingleBranchStrategy("2_Smart_FBCSP (Smart Ch, No Aug)", "smart", lambda b: StandardFBCSP(b, seed=seed)),
            3: SingleBranchStrategy("3_FBCSP-ASP (Smart Ch, No Aug)", "smart", lambda b: ImprovedFBCSP_ASP(b, seed=seed)),
            4: SingleBranchStrategy("4_FBCSP-ASP (Smart Ch, With Aug)", "smart", lambda b: ImprovedFBCSP_ASP(b, seed=seed), use_aug=True),
            5: SingleBranchStrategy("5_FBRiemann (Smart Ch, No Aug)", "smart", lambda b: StandardFBRiemann(b)),
            6: DualBranchEnsembleStrategy("6_Ensemble (Base 9 Ch, Asymmetric)", "base", aug_euclidean=True, aug_riemann=False, seed=seed),
            7: DualBranchEnsembleStrategy("7_Symmetric_Ensemble (Both Aug)", "smart", aug_euclidean=True, aug_riemann=True, seed=seed),
            8: DualBranchEnsembleStrategy("8_Final_Asymmetric_Ensemble", "smart", aug_euclidean=True, aug_riemann=False, seed=seed),
        }
        selected = list(catalog.keys()) if stages is None else stages
        return [catalog[s] for s in selected]