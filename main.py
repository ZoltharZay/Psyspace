# main.py

import argparse
import copy
from collections import deque
from tqdm import tqdm

from environment import MissionEnvironment
from agents import CrewAgent, PSAgent, initialize_crew
from evaluation import SimulationLogger
from llm_api import AVAILABLE_MODELS

# Restored: The list of models for the 'mixed' crew option
MIXED_MODELS = ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano", "gemma3", "qwen3"]

def run_simulation(mission_name: str, iteration: int, crew: list, crew_model: str, psa_model: str, enable_psa: bool):
    """
    Runs one full simulation for a given mission with a pre-initialized crew.
    The crew_model argument is used for correct file naming.
    """
    env = MissionEnvironment(mission_name)
    logger = SimulationLogger(mission_name, crew_model, iteration)
    
    psa = None
    if enable_psa:
        psa = PSAgent(psa_model, env.mission_name, iteration)
        print("Psychological Support Agent (PSA) is ACTIVE.")
    else:
        print("Psychological Support Agent (PSA) is INACTIVE.")

    dialogue_history = deque(maxlen=5)

    print(f"\n--- Starting Simulation: {mission_name} | Iteration: {iteration} | Duration: {env.duration} days ---")
    for day in tqdm(range(1, env.duration + 1), desc="Simulating Mission Days"):
        event = env.get_event_for_day(day)
        
        daily_dialogue = [f"--- Day {day} | Event: {event['description']} ---"]
        
        for agent in crew:
            history_str = "\n".join(dialogue_history) if dialogue_history else "No recent conversation."
            response = agent.respond(env.mission_name, day, event, history_str)
            dialogue_line = f"{agent.name}: \"{response}\""
            
            dialogue_history.append(dialogue_line)
            daily_dialogue.append(dialogue_line)
            
            agent.update_state(event, response)

        if psa:
            interventions = psa.monitor_and_intervene(crew, "\n".join(dialogue_history))
            if interventions:
                daily_dialogue.extend(interventions)
        
        current_states = {agent.name: agent.state.copy() for agent in crew}
        logger.log_day(day, event, "\n".join(daily_dialogue), current_states)

    logger.save_results()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the PsySpace multi-agent LLM simulation.")
    
    model_choices = list(AVAILABLE_MODELS.keys())
    mission_choices = ["test", "mars-500", "hi-seas-1", "hi-seas-2", "hi-seas-4"]

    parser.add_argument("--crew-model", type=str, required=True, choices=model_choices + ["mixed"], help="LLM for crew agents.")
    parser.add_argument("--psa-model", type=str, required=True, choices=model_choices, help="LLM for the PSA agent.")
    parser.add_argument("--mission", type=str, required=True, choices=mission_choices, help="Mission to simulate.")
    parser.add_argument("--iterations", type=int, default=1, help="Number of full simulations to run.")
    parser.add_argument('--enable-psa', action='store_true', help='Enable the Psychological Support Agent.')
    
    args = parser.parse_args()

    from analysis import analyze_results

    print("--- Initializing base crew for all iterations... ---")
    base_env = MissionEnvironment(args.mission)
    base_crew = initialize_crew(
        base_env.mission_name,
        base_env.crew_size,
        args.crew_model,
        MIXED_MODELS,
        iteration=1
    )
    print("--- Base crew initialized. Starting simulations. ---")

    for i in range(1, args.iterations + 1):
        crew_for_this_run = copy.deepcopy(base_crew)
        
        run_simulation(
            mission_name=args.mission,
            iteration=i,
            crew=crew_for_this_run,
            crew_model=args.crew_model,  # Pass the original crew_model argument for logging
            psa_model=args.psa_model,
            enable_psa=args.enable_psa
        )

    if args.iterations > 0:
        print("\n--- All simulations complete. Running final analysis... ---")
        analyze_results(
            results_dir="results",
            mission_name=args.mission,
            crew_model=args.crew_model
        )