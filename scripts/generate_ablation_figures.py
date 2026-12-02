import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

STAGES = {
    "0_Naive_FBCSP (All Ch, No Aug)": "0. Naive FBCSP (All Ch)",
    "1_Base_FBCSP (Base 9 Ch, No Aug)": "1. Base FBCSP",
    "2_Smart_FBCSP (Smart Ch, No Aug)": "2. + Smart Routing",
    "3_FBCSP-ASP (Smart Ch, No Aug)": "3. + ASP Optimization",
    "4_FBCSP-ASP (Smart Ch, With Aug)": "4. + Data Augmentation",
    "5_FBRiemann (Smart Ch, No Aug)": "5. FBRiemann Branch",
    "6_Ensemble (Base 9 Ch, Asymmetric)": "6. Ensemble (Base Ch)",
    "7_Symmetric_Ensemble (Both Aug)": "7. Symmetric Ensemble",
    "8_Final_Asymmetric_Ensemble": "8. Final Asymmetric Ensemble",
}

COL_BASELINE = "1_Base_FBCSP (Base 9 Ch, No Aug)_Acc"
COL_RIEMANN = "5_FBRiemann (Smart Ch, No Aug)_Acc"
COL_ENSEMBLE = "8_Final_Asymmetric_Ensemble_Acc"


def generate_table1(df: pd.DataFrame, available_stages: dict, tables_dir: Path) -> None:
    metrics = ["Acc", "Kappa", "Sens", "Prec"]
    table_data = []

    for orig_col, short_name in available_stages.items():
        row = {"Pipeline Stage": short_name}
        for m in metrics:
            col = f"{orig_col}_{m}"
            if col not in df.columns:
                continue
            data = df[col] * 100 if m != "Kappa" else df[col]
            mean_val, std_val = data.mean(skipna=True), data.std(skipna=True)
            row[f"{m} (Mean ± SD)"] = (
                f"{mean_val:.3f} ± {std_val:.3f}" if m == "Kappa" else f"{mean_val:.2f}% ± {std_val:.2f}%"
            )
        table_data.append(row)

    out_path = tables_dir / "Table_1_Full_Ablation_Summary.csv"
    pd.DataFrame(table_data).to_csv(out_path, index=False)
    print(f"[OK] Table 1 saved -> {out_path}")


def generate_ablation_boxplot(df: pd.DataFrame, available_stages: dict, figures_dir: Path) -> None:
    melted_data = [
        {"Stage": short_name, "Accuracy": val * 100}
        for orig_col, short_name in available_stages.items()
        for val in df[f"{orig_col}_Acc"].dropna()
    ]
    df_melt = pd.DataFrame(melted_data)

    plt.figure(figsize=(14, 6))
    sns.boxplot(data=df_melt, x="Stage", y="Accuracy", hue="Stage", palette="viridis", showfliers=False, legend=False)
    sns.stripplot(data=df_melt, x="Stage", y="Accuracy", color="black", alpha=0.4, size=3, jitter=True)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Accuracy (%)", fontweight="bold")
    plt.xlabel("")
    plt.tight_layout()

    out_path = figures_dir / "Figure_1_Full_Ablation_Distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Figure 1 saved -> {out_path}")


def print_subject_profiling(df: pd.DataFrame) -> None:
    if COL_BASELINE not in df.columns or COL_ENSEMBLE not in df.columns:
        print("[SKIP] Baseline or Ensemble column missing; skipping subject profiling.")
        return

    total = len(df)
    high = df[df[COL_ENSEMBLE] > 0.70]
    mod = df[(df[COL_ENSEMBLE] > 0.50) & (df[COL_ENSEMBLE] <= 0.70)]
    non = df[df[COL_ENSEMBLE] <= 0.50]

    baseline_fail = df[df[COL_BASELINE] <= 0.50]
    rescued = df[(df[COL_BASELINE] <= 0.50) & (df[COL_ENSEMBLE] > 0.50)]

    avg_base_r = rescued[COL_BASELINE].mean() * 100 if len(rescued) > 0 else 0.0
    avg_ens_r = rescued[COL_ENSEMBLE].mean() * 100 if len(rescued) > 0 else 0.0

    print("\n" + "=" * 60)
    print(" SUBJECT PROFILING METRICS")
    print("=" * 60)
    print(f"Total Subjects Evaluated : {total}")
    print("-" * 60)
    print(f"High Responders (>70%)   : {len(high)} ({len(high) / total * 100:.1f}%)")
    print(f"Moderate Responders      : {len(mod)} ({len(mod) / total * 100:.1f}%)")
    print(f"Non-Responders (<=50%)   : {len(non)} ({len(non) / total * 100:.1f}%)")
    print("-" * 60)
    print(f"Baseline Failures (<=50%): {len(baseline_fail)}")
    print(f"Rescued Subjects (>50%)  : {len(rescued)}")
    print(f"Avg Baseline (Rescued)   : {avg_base_r:.2f}%")
    print(f"Avg Ensemble (Rescued)   : {avg_ens_r:.2f}%")
    print(f"Absolute Gain (Rescued)  : +{avg_ens_r - avg_base_r:.2f}%")
    print("=" * 60 + "\n")


def generate_subject_barchart(df: pd.DataFrame, figures_dir: Path) -> None:
    required = [COL_BASELINE, COL_RIEMANN, COL_ENSEMBLE]
    if not all(c in df.columns for c in required):
        print("[SKIP] Missing columns for Figure 3; skipping.")
        return

    df_sorted = df.sort_values(by=COL_ENSEMBLE, ascending=True).reset_index(drop=True)
    x_pos = np.arange(len(df_sorted))
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(x_pos - width, df_sorted[COL_BASELINE] * 100, width, label="1. Baseline FBCSP", color="#1f77b4")
    ax.bar(x_pos, df_sorted[COL_RIEMANN] * 100, width, label="5. Riemannian Branch", color="#ff7f0e")
    ax.bar(x_pos + width, df_sorted[COL_ENSEMBLE] * 100, width, label="8. Final Asymmetric Ensemble", color="#2ca02c")

    ax.axhline(y=50, color="red", linestyle="-", linewidth=2, label="Chance Level (50%)")
    ax.axhline(y=70, color="gray", linestyle="--", linewidth=1.5, alpha=0.7, label="High Responder Threshold (70%)")

    ax.set_ylabel("Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Subjects (Sorted by Ensemble Performance)", fontsize=12, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"S{i + 1}" for i in range(len(df_sorted))], rotation=90, fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left")

    plt.tight_layout()
    out_path = figures_dir / "Figure_3_Subject_Profiling.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Figure 3 saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Ablation Tables and Figures")
    parser.add_argument("--results", type=Path, default=Path("results/ablation_full.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.results.exists():
        raise FileNotFoundError(f"Results CSV not found: {args.results}")

    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.results)
    available_stages = {k: v for k, v in STAGES.items() if f"{k}_Acc" in df.columns}
    if not available_stages:
        raise ValueError("No recognized ablation stage columns found in results CSV.")

    generate_table1(df, available_stages, tables_dir)
    generate_ablation_boxplot(df, available_stages, figures_dir)
    print_subject_profiling(df)
    generate_subject_barchart(df, figures_dir)


if __name__ == "__main__":
    main()