import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# Data definition
# -----------------------------
# Dictionary containing Complex IV activity values for each experimental group.
# Groups:
#   - Sham: surgical control
#   - NS: normal saline
#   - Vehicle: delivery vehicle without treatment
#   - Mito: mitochondrial transplantation treatment
data_raw = {
    "Sham": [371.56, 410.27, 368.72, 385.87, 394.55, 393.09, 391.64],
    "NS": [223.02, 246.75, 228.68, 219.63, 237.36, 228.81, 244.78],
    "Vehicle": [239.35, 225.51, 242.59, 241.47, 228.87, 250.7, 238.07],
    "Mito": [324.43, 313.66, 304.72, 301.3, 307.22, 305.64, 317.61]
}

# -----------------------------
# Create DataFrame
# -----------------------------
# Convert the dictionary into long-format data suitable for statistical testing.
rows = []
for group, values in data_raw.items():
    for val in values:
        rows.append({"Group": group, "Value": val})

df = pd.DataFrame(rows)

# -----------------------------
# One-way ANOVA
# -----------------------------
# Tests whether any significant differences exist among the four groups.
anova_result = stats.f_oneway(
    *[df[df["Group"] == g]["Value"] for g in data_raw.keys()]
)

print("ANOVA Result:")
print(f"F-statistic: {anova_result.statistic:.4f}, "
      f"p-value: {anova_result.pvalue:.4e}\n")

# -----------------------------
# Tukey HSD post hoc test
# -----------------------------
# Identifies which pairs of groups are significantly different.
tukey = pairwise_tukeyhsd(
    endog=df["Value"],
    groups=df["Group"],
    alpha=0.05
)

print("Tukey HSD Results:")
print(tukey)

# -----------------------------
# Plotting
# -----------------------------
plt.figure(figsize=(8, 6))
sns.set_style("ticks")

# Compute the mean and SEM (standard error of the mean) for each group
means = df.groupby("Group")["Value"].mean()
sems = df.groupby("Group")["Value"].sem()

# Order in which groups will appear in the plot
order = ["Sham", "NS", "Vehicle", "Mito"]

# Plot bar chart with error bars
bars = plt.bar(
    order,
    means[order],
    yerr=sems[order],
    capsize=5,
    color=['black', 'gray', 'gray', 'lightgray'],
    edgecolor='black',
    width=0.6
)

# Axis labels and formatting
plt.ylabel("Complex IV activity (U/mg prot)", fontsize=12, fontweight='bold')
plt.xticks(fontsize=10, fontweight='bold')
plt.yticks(fontsize=10, fontweight='bold')
plt.ylim(0, 500)

# -----------------------------
# Significance annotation logic
# -----------------------------
# Convert Tukey results to a DataFrame for easier access
tukey_data = pd.DataFrame(
    data=tukey.summary().data[1:],
    columns=tukey.summary().data[0]
)

def get_p_adj(group1, group2, tukey_df):
    """
    Retrieve the adjusted p-value and rejection decision for a pairwise comparison.
    Returns:
        (p-value, reject) where reject=True means statistically significant.
    """
    row = tukey_df[
        ((tukey_df['group1'] == group1) & (tukey_df['group2'] == group2)) |
        ((tukey_df['group1'] == group2) & (tukey_df['group2'] == group1))
    ]
    if not row.empty:
        return row['p-adj'].values[0], row['reject'].values[0]
    return 1.0, False

# Annotate bars based on Tukey significance
for i, group in enumerate(order):
    height = means[group] + sems[group] + 10  # place annotation above the bar
    annotation = ""

    # Compare group vs Sham (*)
    if group != "Sham":
        p_sham, reject_sham = get_p_adj(group, "Sham", tukey_data)
        if reject_sham:
            annotation += "*"

    # Compare group vs Mito (#)
    if group != "Mito":
        p_mito, reject_mito = get_p_adj(group, "Mito", tukey_data)
        if reject_mito:
            annotation += "#"

    if annotation:
        plt.text(i, height, annotation,
                 ha='center', va='bottom',
                 fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig("../Graphs/anova_plot_complex_iv.png", dpi=300)

print("\nPlot saved as anova_plot_complex_iv.png")
