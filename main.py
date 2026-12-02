import argparse
import warnings
from pathlib import Path

import mlflow
import mne
import pandas as pd

from stroke_bci.evaluation.runner import AblationRunner
from stroke_bci.preprocessing.eeg_preprocessor import EEGDataPreprocessor
from stroke_bci.routing.clinical_selector import ClinicalChannelSelector
from stroke_bci.splitters.factory import SplitterFactory
from stroke_bci.strategies.registry import StrategyRegistry
from stroke_bci.utils.seed import set_seeds

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BANDS = [(2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, 14.0), (14.0, 18.0), (18.0, 24.0), (24.0, 30.0)]


def log_to_mlflow(args: argparse.Namespace, runner: AblationRunner, df: pd.DataFrame) -> None:
    mlflow.set_experiment(args.experiment_name)
    run_name = f"{args.splitter}_stages_{'-'.join(map(str, args.stages))}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "splitter": args.splitter,
            "stages": str(args.stages),
            "seed": args.seed,
            "n_bands": len(BANDS),
        })

        for s in runner.strategies:
            prefix = s.name.split("_")[0]  # e.g., "8"
            mlflow.log_metrics({
                f"stage_{prefix}_acc_mean": float(df[f"{s.name}_Acc"].mean(skipna=True)),
                f"stage_{prefix}_acc_std": float(df[f"{s.name}_Acc"].std(skipna=True)),
                f"stage_{prefix}_kappa_mean": float(df[f"{s.name}_Kappa"].mean(skipna=True)),
                f"stage_{prefix}_sens_mean": float(df[f"{s.name}_Sens"].mean(skipna=True)),
                f"stage_{prefix}_prec_mean": float(df[f"{s.name}_Prec"].mean(skipna=True)),
                f"stage_{prefix}_train_sec": float(df[f"{s.name}_TrainTime"].mean(skipna=True)),
                f"stage_{prefix}_infer_ms": float(df[f"{s.name}_InferTime"].mean(skipna=True)),
            })

        if args.output.exists():
            mlflow.log_artifact(str(args.output))


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-Free Asymmetric Riemannian Ensemble")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--participants", type=Path, default=Path("data/participants.csv"))
    parser.add_argument("--events", type=Path, default=Path("data/task-motor-imagery_events.csv"))
    parser.add_argument("--splitter", choices=["intra_shuffle", "intra_kfold"], default="intra_shuffle")
    parser.add_argument("--stages", type=int, nargs="+", default=[8])
    parser.add_argument("--output", type=Path, default=Path("results/ablation_results.csv"))
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--experiment-name", type=str, default="Stroke_MI_BCI_LeakFree")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    args = parser.parse_args()

    set_seeds(args.seed)

    runner = AblationRunner(
        preprocessor=EEGDataPreprocessor(bands=BANDS, events_path=args.events),
        channel_selector=ClinicalChannelSelector(),
        splitter=SplitterFactory.create(args.splitter, seed=args.seed),
        strategies=StrategyRegistry.build(stages=args.stages, seed=args.seed),
        n_bands=len(BANDS),
        seed=args.seed,
    )

    df = runner.run(args.data_dir, args.participants, args.output)

    if not args.no_mlflow:
        log_to_mlflow(args, runner, df)

    summary = [
        {
            "Stage": s.name,
            "Acc": f"{df[f'{s.name}_Acc'].mean(skipna=True):.2%}",
            "Kappa": f"{df[f'{s.name}_Kappa'].mean(skipna=True):.3f}",
            "Train (s)": f"{df[f'{s.name}_TrainTime'].mean(skipna=True):.2f}",
            "Infer (ms)": f"{df[f'{s.name}_InferTime'].mean(skipna=True):.2f}",
        }
        for s in runner.strategies
    ]
    print("\n" + pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()