import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
# Data Entry
data = {
    "Sham": [
        [89, 87, 89, 90, 84],
        [94, 82, 92, 91, 88],
        [88, 90, 84, 88, 90],
        [91, 91, 90, 87, 87],
        [90, 92, 88, 84, 86],
        [87, 88, 91, 88, 88],
        [90, 87, 86, 86, 92]
    ],
    "NS": [
        [89, 68, 70, 69, 65],
        [90, 62, 72, 67, 70],
        [92, 63, 68, 66, 70],
        [87, 67, 67, 68, 71],
        [88, 65, 69, 67, 74],
        [85, 64, 65, 68, 68],
        [90, 66, 68, 74, 76]
    ],
    "Vehicle": [
        [86, 62, 61, 68, 69],
        [91, 52, 62, 71, 61],
        [89, 64, 70, 64, 65],
        [88, 62, 65, 65, 67],
        [92, 65, 66, 62, 66],
        [87, 60, 64, 66, 66],
        [89, 59, 65, 65, 74]
    ],
    "Mito": [
        [86, 74, 92, 87, 77],
        [92, 76, 80, 80, 84],
        [87, 71, 76, 78, 81],
        [82, 78, 79, 79, 79],
        [77, 75, 77, 81, 88],
        [88, 77, 78, 74, 80],
        [90, 80, 74, 76, 78]
    ]
}
time_points = ["BL", "1h", "2h", "3h", "4h"]
# Prepare DataFrame in Long Format
records = []
for group, values in data.items():
    for subject_idx, subject_data in enumerate(values):
        for time_idx, val in enumerate(subject_data):
            records.append({
                "Group": group,
                "Subject": f"{group}_{subject_idx+1}",
                "Time": time_points[time_idx],
                "Value": val
            })
df = pd.DataFrame(records)
# --- Statistical Analysis (Per Time Point) ---
# We will perform One-Way ANOVA and Tukey HSD at each time point to determine significance for the plot
# * = p < 0.05 vs Sham
# # = p < 0.05 vs Mito
results_by_time = {}
print("--- Statistical Analysis Results ---")
for time in time_points:
    print(f"\nTime Point: {time}")
    df_time = df[df["Time"] == time]
    
    # One-way ANOVA
    groups = [df_time[df_time["Group"] == g]["Value"] for g in data.keys()]
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"ANOVA: F={f_stat:.4f}, p={p_val:.4e}")
    
    # Tukey HSD
    tukey = pairwise_tukeyhsd(endog=df_time["Value"], groups=df_time["Group"], alpha=0.05)
    
    # Store results for plotting
    tukey_data = pd.DataFrame(data=tukey.summary().data[1:], columns=tukey.summary().data[0])
    results_by_time[time] = tukey_data
    
    # Print significant pairs
    print(tukey_data[tukey_data["reject"] == True])
# --- Plotting ---
plt.figure(figsize=(10, 6))
sns.set_style("ticks")
# Calculate Mean and SEM
summary = df.groupby(["Group", "Time"])["Value"].agg(['mean', 'sem']).reset_index()
# Define order and colors
group_order = ["Sham", "NS", "Vehicle", "Mito"]
colors = {"Sham": "blue", "NS": "red", "Vehicle": "green", "Mito": "purple"}
markers = {"Sham": "o", "NS": "s", "Vehicle": "^", "Mito": "v"}
# Plot lines
for group in group_order:
    subset = summary[summary["Group"] == group]
    # Sort by time index to ensure correct plotting order
    subset["TimeIdx"] = subset["Time"].apply(lambda x: time_points.index(x))
    subset = subset.sort_values("TimeIdx")
    
    plt.errorbar(
        x=subset["Time"], 
        y=subset["mean"], 
        yerr=subset["sem"], 
        label=group,
        color=colors[group],
        marker=markers[group],
        capsize=4,
        linewidth=1.5
    )
# Add Annotations
# We iterate through each time point and group to check for significance
# Offset annotations to avoid overlap
y_offsets = {"Sham": 2, "NS": -2, "Vehicle": -4, "Mito": 2}
for time_idx, time in enumerate(time_points):
    tukey_df = results_by_time[time]
    
    for group in group_order:
        if group == "Sham": continue # Don't annotate Sham against itself
        
        # Get mean value for positioning
        mean_val = summary[(summary["Group"] == group) & (summary["Time"] == time)]["mean"].values[0]
        sem_val = summary[(summary["Group"] == group) & (summary["Time"] == time)]["sem"].values[0]
        
        symbol = ""
        
        # Check vs Sham
        row_sham = tukey_df[((tukey_df['group1'] == group) & (tukey_df['group2'] == 'Sham')) | 
                            ((tukey_df['group1'] == 'Sham') & (tukey_df['group2'] == group))]
        if not row_sham.empty and row_sham['reject'].values[0]:
            symbol += "*"
            
        # Check vs Mito
        if group != "Mito":
            row_mito = tukey_df[((tukey_df['group1'] == group) & (tukey_df['group2'] == 'Mito')) | 
                                ((tukey_df['group1'] == 'Mito') & (tukey_df['group2'] == group))]
            if not row_mito.empty and row_mito['reject'].values[0]:
                symbol += "#"
        
        if symbol:
            # Position the text
            # Adjust y position based on group to minimize clutter
            y_pos = mean_val + sem_val + 1.5
            if group in ["NS", "Vehicle"]:
                y_pos = mean_val - sem_val - 3.5 # Put below for lower groups
            
            plt.text(time_idx, y_pos, symbol, ha='center', va='center', fontsize=12, fontweight='bold', color='black')
plt.ylabel("EF (%)", fontsize=12, fontweight='bold')
plt.xlabel("Time", fontsize=12, fontweight='bold')
plt.ylim(50, 100)
plt.legend(loc='upper right', frameon=False)
plt.title("Myocardial Function (EF%) over Time", fontsize=14)
plt.tight_layout()
plt.show()
plt.savefig("../Graphs/rm_anova_plot.png", dpi=300)
print("\nPlot saved as rm_anova_plot.png")