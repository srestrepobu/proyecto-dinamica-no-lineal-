import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import numpy as np


# Data Reconstruction
# Based on Total N=10 per group (inferred from survival rates and death counts)
# Helper to create dataset
def create_group_data(group_name, deaths_at_12, deaths_at_24, deaths_at_48, deaths_at_72, total_n=10):
    times = []
    events = [] # 1=death, 0=censored
    
    # Deaths
    times.extend([12] * deaths_at_12)
    events.extend([1] * deaths_at_12)
    
    times.extend([24] * deaths_at_24)
    events.extend([1] * deaths_at_24)
    
    times.extend([48] * deaths_at_48)
    events.extend([1] * deaths_at_48)
    
    times.extend([72] * deaths_at_72)
    events.extend([1] * deaths_at_72)
    
    # Survivors (Censored at 72h)
    survivors = total_n - len(times)
    times.extend([72] * survivors)
    events.extend([0] * survivors)
    
    return pd.DataFrame({
        "Time": times,
        "Event": events,
        "Group": group_name
    })
# Reconstruct Data
df_sham = create_group_data("Sham", 0, 0, 0, 0)
df_ns = create_group_data("NS", 2, 4, 2, 0)
df_vehicle = create_group_data("Vehicle", 2, 3, 2, 0)
df_mito = create_group_data("Mito", 0, 1, 2, 0)
df_all = pd.concat([df_sham, df_ns, df_vehicle, df_mito], ignore_index=True)
# Pairwise Log-Rank Tests
groups = ["Sham", "NS", "Vehicle", "Mito"]
p_values = {}
print("--- Pairwise Log-Rank Test Results ---")
for g1 in groups:
    for g2 in groups:
        if g1 >= g2: continue
        
        d1 = df_all[df_all["Group"] == g1]
        d2 = df_all[df_all["Group"] == g2]
        
        result = logrank_test(d1["Time"], d2["Time"], event_observed_A=d1["Event"], event_observed_B=d2["Event"])
        p_values[f"{g1} vs {g2}"] = result.p_value
        print(f"{g1} vs {g2}: p={result.p_value:.4f}")
# Plotting
plt.figure(figsize=(10, 6)) # Increased width to accommodate legend
kmf = KaplanMeierFitter()
colors = {"Sham": "blue", "NS": "red", "Vehicle": "green", "Mito": "purple"}
# Plot each group
for group in groups:
    data = df_all[df_all["Group"] == group]
    kmf.fit(data["Time"], data["Event"], label=group)
    kmf.plot_survival_function(ci_show=False, color=colors[group], linewidth=2)
# Customizing Plot
plt.ylim(0, 1.05)
plt.xlim(0, 90) # Increased limit to make room for text
plt.ylabel("Percent survival (%)", fontsize=12, fontweight='bold')
plt.xlabel("Post-ROSC (h)", fontsize=12, fontweight='bold')
plt.title("Survival Rate", fontsize=14)
# Y-axis to percentage
plt.yticks([0.0, 0.5, 1.0], ["0", "50", "100"], fontsize=10, fontweight='bold')
plt.xticks([0, 12, 24, 36, 48, 60, 72], fontsize=10, fontweight='bold')
# Legend - Moved outside
plt.legend(frameon=False, loc='center left', bbox_to_anchor=(1, 0.5))
# Add Annotations based on p-values
# Check NS vs Mito
p_ns_mito = p_values.get("Mito vs NS", p_values.get("NS vs Mito", 1.0))
if p_ns_mito < 0.05:
    # Adjusted position slightly to ensure visibility, though legend is now out of the way
    plt.text(74, 0.20, f"# p={p_ns_mito:.3f}", ha='left', va='center', color='black', fontsize=10)
# Check Vehicle vs Mito
p_veh_mito = p_values.get("Mito vs Vehicle", p_values.get("Vehicle vs Mito", 1.0))
if p_veh_mito < 0.05:
    plt.text(74, 0.30, f"# p={p_veh_mito:.3f}", ha='left', va='center', color='black', fontsize=10)
# Check NS vs Sham
p_ns_sham = p_values.get("NS vs Sham", p_values.get("Sham vs NS", 1.0))
if p_ns_sham < 0.05:
    pass 
plt.tight_layout()
# Save plot
output_file = "../Graphs/survival_plot.png"
plt.savefig(output_file, dpi=300)
print(f"\nPlot saved as {output_file}")
