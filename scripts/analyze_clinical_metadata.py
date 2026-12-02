import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

TARGET_ACC_COL = "8_Final_Asymmetric_Ensemble_Acc"
TARGET_KAPPA_COL = "8_Final_Asymmetric_Ensemble_Kappa"


def categorize_stroke_location(loc_str: object) -> str:
    loc = str(loc_str).lower()
    if any(k in loc for k in ("pons", "medulla", "cerebell")):
        return "Brainstem/Cerebellum"
    if any(k in loc for k in ("basal ganglia", "thalamus", "capsule", "corona")):
        return "Subcortical"
    return "Cortical/Other"


def load_and_merge_data(results_path: Path, metadata_path: Path) -> pd.DataFrame:
    df_res = pd.read_csv(results_path)
    df_meta = pd.read_csv(metadata_path)

    df_res = df_res[[TARGET_ACC_COL, TARGET_KAPPA_COL, "Subject"]].copy()
    df_res.rename(
        columns={
            TARGET_ACC_COL: "Accuracy",
            TARGET_KAPPA_COL: "Kappa",
            "Subject": "Participant_ID",
        },
        inplace=True,
    )

    df_res["Participant_ID"] = df_res["Participant_ID"].astype(str).str.strip()
    df_meta["Participant_ID"] = df_meta["Participant_ID"].astype(str).str.strip()

    df = pd.merge(df_meta, df_res, on="Participant_ID", how="inner")

    if df["Accuracy"].dtype == object:
        df["Accuracy"] = df["Accuracy"].str.rstrip("%").astype(float) / 100.0

    df["Stroke_Category"] = df["StrokeLocation"].apply(categorize_stroke_location)
    return df


def run_unified_analysis(df: pd.DataFrame, tables_dir: Path, figures_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Spearman Correlations & Heatmap
    print("1. CORRELATION WITH CLINICAL SCORES (Spearman)")
    print("-" * 55)
    clinical_vars = ["NIHSS", "MBI", "mRS", "Age", "Duration"]
    spearman_rows = []
    for metric in ("Accuracy", "Kappa"):
        for var in clinical_vars:
            rho, p_val = stats.spearmanr(df[var], df[metric])
            sig = "*" if p_val < 0.05 else ""
            print(f"Target: {metric:8} | Var: {var:8} | rho = {rho:>6.3f} | p = {p_val:>5.3f} {sig}")
            spearman_rows.append({"Target": metric, "Variable": var, "Rho": rho, "P_Value": p_val})

    pd.DataFrame(spearman_rows).to_csv(tables_dir / "stats_spearman_correlations.csv", index=False)

    corr_matrix = df[["Age", "Duration", "NIHSS", "MBI", "mRS", "Accuracy"]].corr(method="spearman")
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.tight_layout()
    plt.savefig(figures_dir / "clinical_correlation_heatmap.png", dpi=300)
    plt.close()

    # 2. Categorical Group Comparisons (T-Test / ANOVA)
    print("\n2. STATISTICAL DIFFERENCES BY CATEGORY")
    print("-" * 55)
    categorical_vars = ["Gender", "ParalysisSide", "IsFirstTime", "Stroke_Category", "Handedness"]
    cat_rows = []

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, cat in enumerate(categorical_vars):
        sns.boxplot(x=cat, y="Accuracy", hue=cat, data=df, ax=axes[i], palette="Set2", legend=False)
        sns.stripplot(x=cat, y="Accuracy", hue=cat, data=df, ax=axes[i], color=".3", size=5, alpha=0.6, legend=False)
        axes[i].set_title(f"BCI Accuracy by {cat}")

        groups = [grp["Accuracy"].values for _, grp in df.groupby(cat)]
        if len(groups) == 2:
            stat, p_val = stats.ttest_ind(groups[0], groups[1])
            test_name = "T-Test"
        else:
            stat, p_val = stats.f_oneway(*groups)
            test_name = "ANOVA"

        print(f"{cat:15} | {test_name:6} | p = {p_val:.4f}" + (" *" if p_val < 0.05 else ""))
        cat_rows.append({"Variable": cat, "Test_Type": test_name, "Statistic": stat, "P_Value": p_val})

    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig(figures_dir / "categorical_boxplots.png", dpi=300)
    plt.close()
    pd.DataFrame(cat_rows).to_csv(tables_dir / "stats_categorical_tests.csv", index=False)

    # 3. Multiple Linear Regression / GLM
    print("\n3. MULTIPLE LINEAR REGRESSION (OLS/GLM)")
    print("-" * 55)
    le = LabelEncoder()
    df_glm = df.copy()
    for col in ("Gender", "ParalysisSide", "Stroke_Category"):
        df_glm[f"{col}_Enc"] = le.fit_transform(df_glm[col])

    X_glm = sm.add_constant(
        df_glm[["Age", "Duration", "NIHSS", "MBI", "mRS", "Gender_Enc", "ParalysisSide_Enc", "Stroke_Category_Enc"]]
    )
    glm_model = sm.OLS(df_glm["Accuracy"], X_glm).fit()
    print(glm_model.summary().tables[1])
    glm_model.summary2().tables[1].to_csv(tables_dir / "stats_glm_results.csv")

    # 4. Random Forest Feature Importance
    print("\n4. PREDICTIVE FEATURE IMPORTANCE (Random Forest)")
    print("-" * 55)
    features = ["Age", "Duration", "NIHSS", "MBI", "mRS", "Gender", "ParalysisSide", "Stroke_Category"]
    X_rf = df[features].copy()
    for col in ("Gender", "ParalysisSide", "Stroke_Category"):
        X_rf[col] = le.fit_transform(X_rf[col])

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_rf, df["Accuracy"])

    importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    for feat, imp in importances.items():
        print(f"  - {feat:15}: {imp:.2%}")

    importances.rename("Importance").to_csv(tables_dir / "stats_rf_feature_importance.csv", index_label="Feature")

    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index, palette="viridis", legend=False)
    plt.title("Which Patient Factors Best Predict BCI Success?")
    plt.xlabel("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(figures_dir / "rf_feature_importance.png", dpi=300)
    plt.close()

    print(f"\n[OK] Tables saved to:  {tables_dir}")
    print(f"[OK] Figures saved to: {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Clinical Metadata vs. BCI Performance")
    parser.add_argument("--results", type=Path, default=Path("results/ablation_full.csv"))
    parser.add_argument("--participants", type=Path, default=Path("data/participants.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    tables_dir = args.output_dir / "tables"
    figures_dir = args.output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_merged = load_and_merge_data(args.results, args.participants)
    run_unified_analysis(df_merged, tables_dir, figures_dir)


if __name__ == "__main__":
    main()