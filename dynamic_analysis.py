import os
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import json
import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# --- Setup & Helper Functions ---

def setup_plots():
    """Sets a professional, publication-ready style for all plots."""
    sns.set_theme(
        context='paper',
        style='whitegrid',
        palette='colorblind',
        font='sans-serif',
        font_scale=1.4
    )
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'

def download_nltk_data():
    """Downloads the VADER lexicon for sentiment analysis if not already present."""
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        print("VADER lexicon not found. Downloading...")
        nltk.download('vader_lexicon')

# --- Core Statistical Functions ---

def bootstrap_mean_ci(data, n_bootstrap=10000, ci=95):
    """Calculates the confidence interval for the mean using bootstrapping."""
    if len(data) < 2:
        return np.mean(data), (np.nan, np.nan)
    
    bootstrap_samples = np.random.choice(data, (n_bootstrap, len(data)), replace=True)
    bootstrap_means = np.mean(bootstrap_samples, axis=1)
    
    lower_bound = (100 - ci) / 2
    upper_bound = 100 - lower_bound
    
    ci_lower = np.percentile(bootstrap_means, lower_bound)
    ci_upper = np.percentile(bootstrap_means, upper_bound)
    return np.mean(data), (ci_lower, ci_upper)

def permutation_test(group1, group2, n_permutations=10000):
    """Performs a permutation test for the difference in means."""
    if len(group1) < 2 or len(group2) < 2:
        return 1.0
        
    observed_diff = np.mean(group1) - np.mean(group2)
    combined = np.concatenate([group1, group2])
    
    count = 0
    for _ in range(n_permutations):
        perm = np.random.permutation(combined)
        perm_group1 = perm[:len(group1)]
        perm_group2 = perm[len(group1):]
        perm_diff = np.mean(perm_group1) - np.mean(perm_group2)
        if abs(perm_diff) >= abs(observed_diff):
            count += 1
            
    p_value = count / n_permutations
    return p_value

# --- Advanced Analysis Functions ---

def analyze_real_data_comparison(df_simulated, mission, model, psa_status, fig_dir):
    """
    Compares the simulated stress trajectory with real psychological data from Mars-500.
    """
    if mission != 'mars-500': return

    real_data_path = os.path.join('real_data', 'mars500_poms_data.csv')
    if not os.path.exists(real_data_path):
        print("    - Mars-500 real data file not found. Skipping comparison.")
        return

    df_real = pd.read_csv(real_data_path)
    df_real['Day'] = (df_real['mission_day'] // 7) * 7
    real_stress = df_real.groupby('Day')['poms_total_mood_disturbance'].mean()

    sim_stress_mean = df_simulated.groupby('Day')['Stress'].mean()
    sim_stress_normalized = (sim_stress_mean - sim_stress_mean.min()) / (sim_stress_mean.max() - sim_stress_mean.min())
    real_stress_normalized = (real_stress - real_stress.min()) / (real_stress.max() - real_stress.min())
    
    plt.figure(figsize=(15, 7))
    sns.lineplot(data=sim_stress_normalized.rolling(21, min_periods=1).mean(), label=f'PsySpace Simulation (Smoothed)', lw=2.5)
    sns.lineplot(data=real_stress_normalized.rolling(3, min_periods=1).mean(), label='Real Mars-500 Data (Smoothed)', lw=2.5, color='red')
    
    plt.title(f'Comparison of Simulated Stress vs. Real Mars-500 Psychological Data\n({model}, {psa_status})')
    plt.ylabel('Normalized Psychological Distress')
    plt.xlabel('Mission Day')
    plt.legend()
    
    filename = os.path.join(fig_dir, 'real_data_comparison_mars500.png')
    plt.savefig(filename)
    plt.close()
    
    print(f"    - Generated real data comparison plot.")

def analyze_crew_cohesion(df, mission, model, psa_status, fig_dir):
    """
    Calculates and plots the crew's social cohesion over time.
    """
    daily_stress_std = df.groupby('Day')['Stress'].std()
    cohesion_score = 1 / (1 + daily_stress_std)
    cohesion_df = cohesion_score.reset_index().rename(columns={'Stress': 'Cohesion_Score'})
    
    stressful_event_days = df[df['Event_Type'] == 'stressful']['Day'].unique()

    plt.figure(figsize=(15, 7))
    sns.lineplot(data=cohesion_df, x='Day', y='Cohesion_Score', lw=2)
    
    for day in stressful_event_days:
        plt.axvline(x=day, color='red', linestyle='--', alpha=0.4, lw=1)
        
    plt.title(f'Crew Cohesion Over Time on {mission}\n({model}, {psa_status})')
    plt.ylabel('Cohesion Score (Lower Variance = Higher Cohesion)')
    plt.xlabel('Mission Day (Red Dashes Indicate Stressful Events)')
    plt.ylim(0, 1)
    
    filename = os.path.join(fig_dir, 'crew_cohesion_over_time.png')
    plt.savefig(filename)
    plt.close()
    
    cohesion_df.to_csv(os.path.join(fig_dir, 'summary_cohesion.csv'), index=False)

def analyze_keystone_agents(df, mission, model, psa_status, fig_dir):
    """
    Identifies agents whose stress levels are highly correlated with the rest of the crew.
    """
    df_pivot = df.pivot_table(index='Day', columns='Agent_Name', values='Stress', aggfunc='mean')
    agents = df_pivot.columns
    influence_data = []

    for agent in agents:
        other_agents = [a for a in agents if a != agent]
        agent_stress = df_pivot[agent]
        crew_stress_minus_agent = df_pivot[other_agents].mean(axis=1)
        
        rolling_corr = agent_stress.rolling(window=14, min_periods=5).corr(crew_stress_minus_agent)
        influence_data.append(rolling_corr.rename(agent))

    if not influence_data: return
    
    influence_df = pd.concat(influence_data, axis=1)
    
    plt.figure(figsize=(15, 8))
    sns.lineplot(data=influence_df)
    plt.title(f'Psychological Keystone Analysis on {mission}\n({model}, {psa_status})')
    plt.ylabel('14-Day Rolling Correlation with Crew Stress')
    plt.xlabel('Mission Day')
    plt.legend(title='Agent', bbox_to_anchor=(1.02, 1), loc='upper left')
    
    filename = os.path.join(fig_dir, 'keystone_agent_analysis.png')
    plt.savefig(filename)
    plt.close()

    influence_df.mean().reset_index().rename(columns={'index': 'Agent', 0: 'Mean_Influence_Score'}).to_csv(os.path.join(fig_dir, 'summary_keystone_agents.csv'), index=False)
    
def analyze_coping_strategies(base_path, mission, model, psa_status, fig_dir):
    """
    Performs a linguistic analysis of dialogue during high-stress periods.
    """
    json_path = os.path.join(base_path)
    json_files = glob.glob(os.path.join(json_path, f'{mission}_{model}_iter*.json'))
    if not json_files: return

    coping_keywords = {
        'Problem-Focused': ['fix', 'solution', 'plan', 'solve', 'analyze', 'protocol', 'recalibrate', 'system', 'check'],
        'Emotion-Focused': ['feel', 'support', 'together', 'calm', 'talk', 'share', 'bond', 'team', 'help'],
        'Avoidance': ['ignore', 'later', 'not now', 'distraction', 'forget it', 'move on']
    }
    
    strategy_counts = {k: 0 for k in coping_keywords}
    
    for file in json_files:
        with open(file, 'r', encoding='utf-8') as f:
            log_data = json.load(f)
            
        for day_log in log_data:
            if day_log['event_type'] == 'stressful':
                dialogue = day_log['dialogue'].lower()
                for strategy, keywords in coping_keywords.items():
                    if any(keyword in dialogue for keyword in keywords):
                        strategy_counts[strategy] += 1
                        
    if sum(strategy_counts.values()) == 0: return

    df_coping = pd.DataFrame(list(strategy_counts.items()), columns=['Strategy', 'Count'])
    
    plt.figure(figsize=(10, 7))
    plt.pie(df_coping['Count'], labels=df_coping['Strategy'], autopct='%1.1f%%',
            colors=sns.color_palette('pastel'), wedgeprops={'edgecolor': 'white'}, textprops={'fontsize': 14, 'fontweight': 'bold'})
    plt.title(f'Linguistic Coping Strategies During Stressful Events\n({model} on {mission}, {psa_status})')
    
    filename = os.path.join(fig_dir, 'coping_strategies_pie_chart.png')
    plt.savefig(filename)
    plt.close()
    
    df_coping.to_csv(os.path.join(fig_dir, 'summary_coping_strategies.csv'), index=False)

def analyze_psa_effectiveness_bootstrapped(base_dir, mission, model, fig_dir, results_summary):
    """
    Performs a bootstrapped A/B test comparing PSA on vs. off.
    """
    path_with = os.path.join(base_dir, model, 'with_psa', f'{mission}_{model}_iter*.csv')
    path_without = os.path.join(base_dir, model, 'without_psa', f'{mission}_{model}_iter*.csv')

    df_with = pd.concat([pd.read_csv(f) for f in glob.glob(path_with)], ignore_index=True)
    df_without = pd.concat([pd.read_csv(f) for f in glob.glob(path_without)], ignore_index=True)

    if df_with.empty or df_without.empty: return

    df_with['iteration'] = (df_with['Day'] == 1).cumsum()
    stress_with = df_with.groupby('iteration')['Stress'].mean().values
    
    df_without['iteration'] = (df_without['Day'] == 1).cumsum()
    stress_without = df_without.groupby('iteration')['Stress'].mean().values

    p_value = permutation_test(stress_with, stress_without)
    
    mean_with, (ci_low_with, ci_high_with) = bootstrap_mean_ci(stress_with)
    mean_without, (ci_low_without, ci_high_without) = bootstrap_mean_ci(stress_without)

    plt.figure(figsize=(8, 7))
    sns.pointplot(data=[stress_without, stress_with], errorbar=None, join=False,
                  palette=['#ff7f0e', '#1f77b4'], markers='d', scale=2)
    plt.errorbar(x=[0, 1], y=[mean_without, mean_with], 
                 yerr=np.array([[mean_without - ci_low_without, mean_with - ci_low_with], 
                                [ci_high_without - mean_without, ci_high_with - mean_with]]),
                 fmt='none', c='black', capsize=10)

    plt.xticks([0, 1], ['Without PSA', 'With PSA'])
    plt.ylabel('Mean Mission Stress (with 95% CI)')
    plt.title(f'PSA Effectiveness on {mission} ({model})')
    plt.text(0.5, 0.9, f'Permutation p-value = {p_value:.4f}',
             horizontalalignment='center', transform=plt.gca().transAxes,
             bbox=dict(facecolor='white', alpha=0.8))
    plt.savefig(os.path.join(fig_dir, f'psa_effectiveness_comparison_{mission}_{model}.png'))
    plt.close()
    
    results_summary.append(pd.DataFrame([{
        'Mission': mission, 'Model': model,
        'Mean Stress (With PSA)': mean_with, 'CI (With PSA)': f"[{ci_low_with:.3f}, {ci_high_with:.3f}]",
        'Mean Stress (Without PSA)': mean_without, 'CI (Without PSA)': f"[{ci_low_without:.3f}, {ci_high_without:.3f}]",
        'p-value': p_value
    }]))

# --- Main Execution Block ---

def process_condition(base_path, mission, model, psa_status):
    """
    A wrapper to run analyses that don't compare across conditions.
    """
    print(f"\n--- Analyzing [{model}/{mission}/{psa_status}] ---")
    
    csv_path_pattern = os.path.join(base_path, f'{mission}_{model}_iter*.csv')
    csv_files = glob.glob(csv_path_pattern)
    if not csv_files:
        print("  - No CSV data found. Skipping.")
        return

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    
    fig_dir = os.path.join('analysis_output', mission, model, psa_status)
    os.makedirs(fig_dir, exist_ok=True)

    # Run the set of individual analyses
    analyze_real_data_comparison(df, mission, model, psa_status, fig_dir)
    analyze_crew_cohesion(df, mission, model, psa_status, fig_dir)
    analyze_keystone_agents(df, mission, model, psa_status, fig_dir)
    analyze_coping_strategies(base_path, mission, model, psa_status, fig_dir)
    
    print(f"  - Analysis complete. Figures saved to '{fig_dir}'")

if __name__ == '__main__':
    RESULTS_DIR = 'results'
    OUTPUT_DIR = 'analysis_output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    setup_plots()
    
    print("--- Starting Comprehensive NeurIPS Analysis Suite ---")
    
    models = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d))]
    
    psa_effectiveness_summary = []

    for model in models:
        model_path = os.path.join(RESULTS_DIR, model)
        path_with_psa = os.path.join(model_path, 'with_psa')
        path_without_psa = os.path.join(model_path, 'without_psa')
        
        missions_with_psa = []
        missions_without_psa = []

        if os.path.exists(path_with_psa):
            missions_with_psa = list(set([f.split('_')[0] for f in os.listdir(path_with_psa) if f.endswith('.csv') and '_iter' in f]))
            for mission in missions_with_psa:
                process_condition(path_with_psa, mission, model, 'with_psa')
        
        if os.path.exists(path_without_psa):
            missions_without_psa = list(set([f.split('_')[0] for f in os.listdir(path_without_psa) if f.endswith('.csv') and '_iter' in f]))
            for mission in missions_without_psa:
                process_condition(path_without_psa, mission, model, 'without_psa')
        
        print(f"\n--- Running Bootstrapped PSA Effectiveness for [{model}] ---")
        all_missions = list(set(missions_with_psa + missions_without_psa))
        for mission in all_missions:
            comp_fig_dir = os.path.join(OUTPUT_DIR, mission, 'comparisons')
            os.makedirs(comp_fig_dir, exist_ok=True)
            analyze_psa_effectiveness_bootstrapped(RESULTS_DIR, mission, model, comp_fig_dir, psa_effectiveness_summary)

    if psa_effectiveness_summary:
        pd.concat(psa_effectiveness_summary).to_csv(os.path.join(OUTPUT_DIR, 'summary_psa_effectiveness.csv'), index=False)
        print("\nSaved 'summary_psa_effectiveness.csv'")

    print("\n--- Full Analysis Complete ---")
    print(f"All outputs saved to the '{OUTPUT_DIR}' directory.")