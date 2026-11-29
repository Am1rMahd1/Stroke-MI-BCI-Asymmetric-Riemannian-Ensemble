import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

# ==========================================================
# Configuration and Data Loading
# ==========================================================
csv_path = '../0.6_ablation_study_logical_proof.csv'
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find {csv_path}. Please ensure the file exists.")
    exit()

# All 8 stages logically ordered
stages = {
    '1_FBCSP (Base Channels, No Aug)': '1. Base FBCSP',
    '2_FBCSP (Smart Channels, No Aug)': '2. + Smart Routing',
    '3_FBCSP-ASP (Smart Channels, No Aug)': '3. + ASP Optimization',
    '4_FBCSP-ASP (Smart Channels, With Aug)': '4. + Data Augmentation',
    '5_FBRiemann (Smart Channels, No Aug)': '5. FBRiemann Branch',
    '7_Ensemble_Full (Base Channels, With Aug)': '6. Ensemble (Base Channels)',
    '8_Ensemble_Symmetric (Both Branches Augmented)': '7. Symmetric Ensemble',
    '6_Ensemble_Full (FBCSP-ASP+Aug & Riemann+NoAug)': '8. Final Asymmetric Ensemble'
}

# ==========================================================
# PART 1: Table 1 Generation (Comprehensive Performance Summary)
# ==========================================================
metrics = ['Acc', 'Kappa', 'Sens', 'Prec']
table_data = []

for orig_col, short_name in stages.items():
    row = {'Pipeline Stage': short_name}
    for m in metrics:
        # Multiply by 100 for percentage metrics, keep Kappa as decimal
        data = df[f"{orig_col}_{m}"] * 100 if m != 'Kappa' else df[f"{orig_col}_{m}"]
        mean_val, std_val = data.mean(), data.std()

        if m == 'Kappa':
            row[f'{m} (Mean ± SD)'] = f"{mean_val:.3f} ± {std_val:.3f}"
        else:
            row[f'{m} (Mean ± SD)'] = f"{mean_val:.2f}% ± {std_val:.2f}%"
    table_data.append(row)

df_table = pd.DataFrame(table_data)
df_table.to_csv('Table_1_Full_Ablation_Summary.csv', index=False)
print("✅ Table 1 saved as 'Table_1_Full_Ablation_Summary.csv'")


# ==========================================================
# PART 2: Figure 1 Generation (Ablation Boxplot)
# ==========================================================
melted_data = []
for orig_col, short_name in stages.items():
    for idx, row in df.iterrows():
        melted_data.append({'Stage': short_name, 'Accuracy': row[f"{orig_col}_Acc"] * 100})
df_melt = pd.DataFrame(melted_data)

plt.figure(figsize=(14, 6))
sns.boxplot(data=df_melt, x='Stage', y='Accuracy', palette="viridis", showfliers=False)
sns.stripplot(data=df_melt, x='Stage', y='Accuracy', color='black', alpha=0.4, size=3, jitter=True)
plt.xticks(rotation=30, ha='right')
plt.ylabel('Accuracy (%)', fontweight='bold')
plt.xlabel('')
plt.tight_layout()
plt.savefig('Figure_1_Full_Ablation_Distribution.png', dpi=300)
plt.close()
print("✅ Figure 1 saved as 'Figure_1_Full_Ablation_Distribution.png'")


# ==========================================================
# PART 3: Section 3.3 Subject Profiling Metrics for LaTeX
# ==========================================================
col_baseline = "1_FBCSP (Base Channels, No Aug)_Acc"
col_riemann = "5_FBRiemann (Smart Channels, No Aug)_Acc"
col_ensemble = "6_Ensemble_Full (FBCSP-ASP+Aug & Riemann+NoAug)_Acc"

total_subjects = len(df)

# Tier Classification
high_responders = df[df[col_ensemble] > 0.70]
moderate_responders = df[(df[col_ensemble] > 0.50) & (df[col_ensemble] <= 0.70)]
non_responders = df[df[col_ensemble] <= 0.50]

count_high = len(high_responders)
count_mod = len(moderate_responders)
count_non = len(non_responders)

pct_high = (count_high / total_subjects) * 100
pct_mod = (count_mod / total_subjects) * 100
pct_non = (count_non / total_subjects) * 100

# The Rescue Effect
baseline_failures = df[df[col_baseline] <= 0.50]
count_baseline_failures = len(baseline_failures)

rescued_subjects = df[(df[col_baseline] <= 0.50) & (df[col_ensemble] > 0.50)]
count_rescued = len(rescued_subjects)

if count_rescued > 0:
    avg_baseline_rescued = rescued_subjects[col_baseline].mean() * 100
    avg_ensemble_rescued = rescued_subjects[col_ensemble].mean() * 100
    absolute_gain_rescued = avg_ensemble_rescued - avg_baseline_rescued
else:
    avg_baseline_rescued, avg_ensemble_rescued, absolute_gain_rescued = 0, 0, 0

print("\n" + "="*60)
print(" MANUSCRIPT METRICS FOR SECTION 3.3 (Subject Profiling)")
print("="*60)
print(f"Total Subjects Evaluated : {total_subjects}")
print("-" * 60)
print(f"High Responders (>70%)   : {count_high} ({pct_high:.1f}%)")
print(f"Moderate Responders      : {count_mod} ({pct_mod:.1f}%)")
print(f"Non-Responders (<=50%)   : {count_non} ({pct_non:.1f}%)")
print("-" * 60)
print(f"Baseline Failures (<=50%): {count_baseline_failures}")
print(f"Rescued Subjects (>50%)  : {count_rescued}")
print(f"Avg Baseline Acc of Rescued Group : {avg_baseline_rescued:.2f}%")
print(f"Avg Ensemble Acc of Rescued Group : {avg_ensemble_rescued:.2f}%")
print(f"Absolute Gain for Rescued Group   : +{absolute_gain_rescued:.2f}%")
print("="*60 + "\n")


# ==========================================================
# PART 4: Figure 3 Generation (Subject-Level Bar Chart)
# ==========================================================
# Sort dataframe by Ensemble accuracy ascending
df_sorted = df.sort_values(by=col_ensemble, ascending=True).reset_index(drop=True)

x_pos = np.arange(total_subjects)
width = 0.25

fig, ax = plt.subplots(figsize=(16, 7))

# Plot bars
ax.bar(x_pos - width, df_sorted[col_baseline] * 100, width, label='1. Baseline FBCSP', color='#1f77b4')
ax.bar(x_pos, df_sorted[col_riemann] * 100, width, label='5. Riemannian Branch', color='#ff7f0e')
ax.bar(x_pos + width, df_sorted[col_ensemble] * 100, width, label='8. Final Asymmetric Ensemble', color='#2ca02c')

# Add chance level and threshold lines
ax.axhline(y=50, color='red', linestyle='-', linewidth=2, label='Chance Level (50%)')
ax.axhline(y=70, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='High Responder Threshold (70%)')

ax.set_ylabel('Classification Accuracy (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Subjects (Sorted by Ensemble Performance)', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels([f"S{i+1}" for i in range(total_subjects)], rotation=90, fontsize=8)
ax.set_ylim(0, 100)
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('Figure_3_Subject_Profiling.png', dpi=300)
plt.close()
print("✅ Figure 3 saved as 'Figure_3_Subject_Profiling.png'")