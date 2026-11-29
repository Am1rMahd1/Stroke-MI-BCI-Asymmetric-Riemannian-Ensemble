import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import warnings

# Suppress specific seaborn future warnings for cleaner console output
warnings.filterwarnings('ignore', category=FutureWarning)

# ==========================================
# 1. Load and Preprocess Data
# ==========================================
def categorize_stroke_location(loc_str):
    """Groups complex stroke locations into 3 distinct neurological categories."""
    loc = str(loc_str).lower()
    if 'pons' in loc or 'medulla' in loc or 'cerebell' in loc:
        return 'Brainstem/Cerebellum'
    elif 'basal ganglia' in loc or 'thalamus' in loc or 'capsule' in loc or 'corona' in loc:
        return 'Subcortical'
    else:
        return 'Cortical/Other'

def load_and_merge_data(results_path, metadata_path):
    df_res = pd.read_csv(results_path)
    df_meta = pd.read_csv(metadata_path)

    # Extract target columns
    target_acc_col = '6_Ensemble_Full (FBCSP-ASP+Aug & Riemann+NoAug)_Acc'
    target_kappa_col = '6_Ensemble_Full (FBCSP-ASP+Aug & Riemann+NoAug)_Kappa'

    df_res = df_res[[target_acc_col, target_kappa_col, 'Subject']].copy()
    df_res.rename(columns={
        target_acc_col: 'Accuracy',
        target_kappa_col: 'Kappa',
        'Subject': 'Participant_ID'
    }, inplace=True)

    # Clean IDs for merging
    df_res['Participant_ID'] = df_res['Participant_ID'].astype(str).str.strip()
    df_meta['Participant_ID'] = df_meta['Participant_ID'].astype(str).str.strip()

    df = pd.merge(df_meta, df_res, on='Participant_ID', how='inner')

    # Format Accuracy as float
    if df['Accuracy'].dtype == object:
        df['Accuracy'] = df['Accuracy'].str.rstrip('%').astype('float') / 100.0

    # Categorize Stroke
    df['Stroke_Category'] = df['StrokeLocation'].apply(categorize_stroke_location)

    return df

# ==========================================
# 2. Unified Analytical Approaches
# ==========================================
def run_unified_analysis(df):
    print("🚀 Starting Unified BCI Clinical Metadata Analysis...\n")
    sns.set_theme(style="whitegrid")

    # ---------------------------------------------------------
    # A. Spearman Correlations (With p-values) & Heatmap
    # ---------------------------------------------------------
    print("📊 1. CORRELATION WITH CLINICAL SCORES (Spearman)")
    print("-" * 55)

    clinical_vars = ['NIHSS', 'MBI', 'mRS', 'Age', 'Duration']
    metrics = ['Accuracy', 'Kappa']
    spearman_results = []

    for metric in metrics:
        for var in clinical_vars:
            rho, p_val = stats.spearmanr(df[var], df[metric])
            sig = "*" if p_val < 0.05 else ""
            print(f"Target: {metric:8} | Var: {var:8} | rho = {rho:>6.3f} | p-value = {p_val:>5.3f} {sig}")
            spearman_results.append({'Target': metric, 'Variable': var, 'Rho': rho, 'P_Value': p_val})

    # Save to CSV
    df_spearman = pd.DataFrame(spearman_results)
    df_spearman.to_csv('stats_spearman_correlations.csv', index=False)

    # Plot Heatmap (Accuracy only to match original)
    numeric_cols = ['Age', 'Duration', 'NIHSS', 'MBI', 'mRS', 'Accuracy']
    corr_matrix = df[numeric_cols].corr(method='spearman')

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.tight_layout()
    plt.savefig('clinical_correlation_heatmap.png')
    plt.close()

    # ---------------------------------------------------------
    # B. Categorical Group Comparisons (T-Tests / ANOVA)
    # ---------------------------------------------------------
    print("\n⚖️ 2. STATISTICAL DIFFERENCES BY CATEGORY")
    print("-" * 55)

    # Added Handedness to the plotting and testing loop
    categorical_vars = ['Gender', 'ParalysisSide', 'IsFirstTime', 'Stroke_Category', 'Handedness']
    categorical_results = []

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, cat in enumerate(categorical_vars):
        # Plotting (Fixed FutureWarning by assigning hue=cat)
        sns.boxplot(x=cat, y='Accuracy', hue=cat, data=df, ax=axes[i], palette="Set2", legend=False)
        sns.stripplot(x=cat, y='Accuracy', hue=cat, data=df, ax=axes[i], color=".3", size=5, alpha=0.6, legend=False)
        axes[i].set_title(f'BCI Accuracy by {cat}')

        # Statistical Testing
        groups = [group['Accuracy'].values for name, group in df.groupby(cat)]
        if len(groups) == 2:
            stat, p_val = stats.ttest_ind(groups[0], groups[1])
            test_name = "T-Test"
        elif len(groups) > 2:
            stat, p_val = stats.f_oneway(*groups)
            test_name = "ANOVA"

        print(f"{cat:15} | {test_name:6} | p-value = {p_val:.4f} " + ("*(Significant)*" if p_val < 0.05 else ""))
        categorical_results.append({'Variable': cat, 'Test_Type': test_name, 'Statistic': stat, 'P_Value': p_val})

    # Remove the 6th empty subplot (since we have 5 categorical vars)
    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig('categorical_boxplots.png')
    plt.close()

    # Save to CSV
    df_categorical = pd.DataFrame(categorical_results)
    df_categorical.to_csv('stats_categorical_tests.csv', index=False)

    # ---------------------------------------------------------
    # C. Generalized Linear Model (GLM) for Table 2
    # ---------------------------------------------------------
    print("\n📈 3. MULTIPLE LINEAR REGRESSION / GLM")
    print("-" * 55)

    le = LabelEncoder()
    df_glm = df.copy()
    df_glm['Gender_Enc'] = le.fit_transform(df_glm['Gender'])
    df_glm['ParalysisSide_Enc'] = le.fit_transform(df_glm['ParalysisSide'])
    df_glm['Stroke_Category_Enc'] = le.fit_transform(df_glm['Stroke_Category'])

    X_glm = df_glm[['Age', 'Duration', 'NIHSS', 'MBI', 'mRS', 'Gender_Enc', 'ParalysisSide_Enc', 'Stroke_Category_Enc']]
    X_glm = sm.add_constant(X_glm)
    y_glm = df_glm['Accuracy']

    glm_model = sm.OLS(y_glm, X_glm).fit()
    print(glm_model.summary().tables[1])

    # Extract GLM summary to DataFrame and save to CSV
    # summary2().tables[1] naturally returns a Pandas DataFrame of the results
    df_glm_summary = glm_model.summary2().tables[1]
    df_glm_summary.to_csv('stats_glm_results.csv')

    # ---------------------------------------------------------
    # D. Random Forest Feature Importance
    # ---------------------------------------------------------
    print("\n🧠 4. PREDICTIVE FEATURE IMPORTANCE (Random Forest)")
    print("-" * 55)

    features = ['Age', 'Duration', 'NIHSS', 'MBI', 'mRS', 'Gender', 'ParalysisSide', 'Stroke_Category']
    X_rf = df[features].copy()
    y_rf = df['Accuracy']

    for col in ['Gender', 'ParalysisSide', 'Stroke_Category']:
        X_rf[col] = le.fit_transform(X_rf[col])

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_rf, y_rf)

    importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

    for feat, imp in importances.items():
        print(f"  - {feat:15}: {imp:.2%}")

    # Save to CSV
    importances.rename("Importance").to_csv('stats_rf_feature_importance.csv', index_label="Feature")

    # Plot Importance (Fixed FutureWarning by assigning y to hue)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index, palette="viridis", legend=False)
    plt.title('Which Patient Factors Best Predict BCI Success?')
    plt.xlabel('Random Forest Feature Importance')
    plt.tight_layout()
    plt.savefig('rf_feature_importance.png')
    plt.close()

    print("\n✅ Unified Analysis complete!")
    print("📂 Generated CSV Files:")
    print("   - stats_spearman_correlations.csv")
    print("   - stats_categorical_tests.csv")
    print("   - stats_glm_results.csv")
    print("   - stats_rf_feature_importance.csv")
    print("🖼️ Generated Image Files:")
    print("   - clinical_correlation_heatmap.png")
    print("   - categorical_boxplots.png")
    print("   - rf_feature_importance.png")

if __name__ == "__main__":
    try:
        # Define paths to your specific files
        RESULTS_CSV = '../0.6_ablation_study_logical_proof.csv'
        METADATA_CSV = '../data/participants.csv'

        df_merged = load_and_merge_data(RESULTS_CSV, METADATA_CSV)
        run_unified_analysis(df_merged)

    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please ensure the CSV paths are correct relative to where you are running the script.")