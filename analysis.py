# analysis.py

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_results(results_dir: str, mission_name: str, crew_model: str):
    """
    Analyzes both crew-level averages and individual agent trajectories.
    Saves an enhanced summary CSV with both average and individual stats.
    """
    print(f"\nAnalyzing results for {mission_name} with {crew_model} crew...")
    search_pattern = os.path.join(results_dir, f"{mission_name}_{crew_model}_iter*.csv")
    file_list = glob.glob(search_pattern)

    if not file_list:
        print("No simulation result files found to analyze.")
        return

    print(f"Found {len(file_list)} iteration file(s) to analyze.")
    combined_df = pd.concat([pd.read_csv(f) for f in file_list])

    # --- 1. CREW-LEVEL ANALYSIS (AVERAGES) ---
    crew_analysis_df = combined_df.groupby('Day').agg({
        'Stress': ['mean', 'std'],
        'Loneliness': ['mean', 'std'],
    }).reset_index()
    crew_analysis_df.columns = [f"Avg_{col[0]}_{col[1]}" for col in crew_analysis_df.columns]
    crew_analysis_df.rename(columns={'Avg_Day_': 'Day'}, inplace=True)
    crew_analysis_df.fillna(0, inplace=True)

    # --- 2. INDIVIDUAL-LEVEL ANALYSIS (FOR SUMMARY FILE) ---
    # Calculate the mean state for each agent on each day across all iterations
    individual_avg_df = combined_df.groupby(['Day', 'Agent_Name'])[['Stress', 'Loneliness']].mean().reset_index()

    # Pivot the table to get a "wide" format with one column per agent per metric
    pivot_stress = individual_avg_df.pivot(index='Day', columns='Agent_Name', values='Stress')
    pivot_loneliness = individual_avg_df.pivot(index='Day', columns='Agent_Name', values='Loneliness')

    # Rename columns to be more descriptive, e.g., "Dr. Aris Thorne_Stress"
    pivot_stress.columns = [f"{name}_Stress" for name in pivot_stress.columns]
    pivot_loneliness.columns = [f"{name}_Loneliness" for name in pivot_loneliness.columns]

    # --- 3. MERGE AND SAVE ENHANCED SUMMARY ---
    # Merge the crew averages with the individual agent stats
    final_summary_df = pd.merge(crew_analysis_df, pivot_stress, on='Day')
    final_summary_df = pd.merge(final_summary_df, pivot_loneliness, on='Day')

    summary_filename = os.path.join(results_dir, f"ANALYSIS_SUMMARY_ENHANCED_{mission_name}_{crew_model}.csv")
    final_summary_df.to_csv(summary_filename, index=False)
    print(f"✅ Enhanced analysis summary with individual stats saved to: {summary_filename}")

    # --- 4. GENERATE PLOTS ---
    generate_average_plots(crew_analysis_df, mission_name, crew_model, results_dir)
    generate_individual_plots(combined_df, mission_name, crew_model, results_dir)


def generate_average_plots(df: pd.DataFrame, mission_name: str, crew_model: str, results_dir: str):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(2, 1, figsize=(15, 12), sharex=True)
    fig.suptitle(f'Average Psychological Trends for {mission_name} (Crew: {crew_model})', fontsize=20, y=0.97)

    metrics = [{'name': 'Stress', 'col': 'Avg_Stress', 'color': '#d62728'},
               {'name': 'Loneliness', 'col': 'Avg_Loneliness', 'color': '#1f77b4'}]

    for i, metric in enumerate(metrics):
        mean_col, std_col = f"{metric['col']}_mean", f"{metric['col']}_std"
        ax[i].plot(df['Day'], df[mean_col], label=f"Mean {metric['name']}", color=metric['color'], linewidth=2)
        ax[i].fill_between(df['Day'], df[mean_col] - df[std_col], df[mean_col] + df[std_col],
                         color=metric['color'], alpha=0.15, label=f"Std. Dev.")
        ax[i].set_title(f"Average Crew {metric['name']}", fontsize=14)
        ax[i].set_ylabel("Level (0 to 1)")
        ax[i].set_ylim(0, 1)
        ax[i].legend()

    ax[1].set_xlabel("Mission Day", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plot_filename = os.path.join(results_dir, f"PLOT_AVG_TRENDS_{mission_name}_{crew_model}.png")
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"📈 Average crew trend plot saved to: {plot_filename}")


def generate_individual_plots(df: pd.DataFrame, mission_name: str, crew_model: str, results_dir: str):
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(15, 8))
    
    sns.lineplot(data=df, x='Day', y='Stress', hue='Agent_Name', errorbar='sd', linewidth=1.5)

    plt.title(f'Individual Crew Member Stress Levels for {mission_name} (Crew: {crew_model})', fontsize=18)
    plt.ylabel('Stress Level (0 to 1)', fontsize=12)
    plt.xlabel('Mission Day', fontsize=12)
    plt.ylim(0, 1)
    plt.legend(title='Crew Member', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    
    plot_filename = os.path.join(results_dir, f"PLOT_INDIVIDUAL_STRESS_{mission_name}_{crew_model}.png")
    plt.savefig(plot_filename, dpi=300)
    plt.close()
    print(f"📊 Individual stress plot saved to: {plot_filename}")