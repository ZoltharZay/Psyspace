# agents.py

import json
import time
from llm_api import get_llm_response
from prompts import INITIAL_CREW_GENERATION_PROMPT, CREW_RESPONSE_PROMPT, STATE_UPDATE_PROMPT, PSA_INTERVENTION_PROMPT, PSA_EFFECTIVENESS_PROMPT
from prompts_logger import PromptLogger

class CrewAgent:
    def __init__(self, name: str, background: str, profile: dict, model: str, mission_name: str, iteration: int):
        self.name = name
        self.background = background
        self.model = model
        self.state = {
            **profile,
            "Stress": 0.1,
            "Loneliness": 0.1
        }
        self.logger = PromptLogger(mission_name, iteration, self.name, self.model)

    def respond(self, mission_name: str, day: int, event: dict, dialogue_history: str) -> str:
        prompt = CREW_RESPONSE_PROMPT.format(
            agent_name=self.name,
            mission_name=mission_name,
            day=day,
            event_description=event['description'],
            dialogue_history=dialogue_history,
            **self.state
        )
        response = get_llm_response(self.model, prompt, temperature=0.75, logger=self.logger)
        return response

    def update_state(self, event: dict, dialogue: str):
        prompt = STATE_UPDATE_PROMPT.format(
            agent_name=self.name,
            event_description=event['description'],
            dialogue=dialogue,
            **self.state
        )
        try:
            # Use the agent's own assigned model for state updates
            response_json = get_llm_response(self.model, prompt, temperature=0.2, json_mode=True, logger=self.logger)
            deltas = json.loads(response_json)
            
            self.state["Stress"] += deltas.get("delta_stress", 0.0)
            self.state["Loneliness"] += deltas.get("delta_loneliness", 0.0)

            self.state["Stress"] = max(0.0, min(1.0, self.state["Stress"]))
            self.state["Loneliness"] = max(0.0, min(1.0, self.state["Loneliness"]))

        except (json.JSONDecodeError, TypeError) as e:
            print(f"Warning: Could not parse state update JSON. Skipping update for {self.name}. Error: {e}")
            print(f"Received: {response_json}")

class PSAgent:
    def __init__(self, model: str, mission_name: str, iteration: int):
        self.model = model
        self.stress_threshold = 0.7
        self.logger = PromptLogger(mission_name, iteration, "PSA", self.model)

    def monitor_and_intervene(self, crew: list, dialogue_history: str):
        interventions = []
        for agent in crew:
            if agent.state["Stress"] > self.stress_threshold:
                print(f"PSA identifies high stress in {agent.name}. Intervening...")
                
                intervention_prompt = PSA_INTERVENTION_PROMPT.format(
                    agent_name=agent.name,
                    stress_level=f"{agent.state['Stress']:.2f}",
                    loneliness_level=f"{agent.state['Loneliness']:.2f}",
                    dialogue_history=dialogue_history
                )
                intervention_text = get_llm_response(self.model, intervention_prompt, temperature=0.6, logger=self.logger)
                
                effectiveness_prompt = PSA_EFFECTIVENESS_PROMPT.format(
                    intervention_text=intervention_text,
                    **agent.state
                )
                
                # Use the PSA's own assigned model for the effectiveness check
                effectiveness_response_str = get_llm_response(
                    self.model, effectiveness_prompt, temperature=0.1, json_mode=True, logger=self.logger
                )

                try:
                    effectiveness_result = json.loads(effectiveness_response_str)
                    is_effective = effectiveness_result.get("effective", False)
                    reason = effectiveness_result.get("reason", "No reason provided.")

                    if is_effective:
                        print(f"✅ PSA Intervention for {agent.name} was effective. Reason: {reason}")
                        agent.state["Stress"] -= 0.15
                        agent.state["Stress"] = max(0.0, agent.state["Stress"])
                        outcome_note = "(Note: The intervention was assessed as effective, reducing stress.)"
                    else:
                        print(f"❌ PSA Intervention for {agent.name} was ineffective. Reason: {reason}")
                        outcome_note = "(Note: The intervention was assessed as ineffective.)"

                except (json.JSONDecodeError, TypeError):
                    outcome_note = "(Note: Could not assess intervention effectiveness.)"
                    print(f"Warning: Could not parse PSA effectiveness JSON: {effectiveness_response_str}")

                intervention_dialogue = f"PSA (to {agent.name}, privately): {intervention_text} {outcome_note}"
                interventions.append(intervention_dialogue)
        
        return interventions

def initialize_crew(mission_name: str, crew_size: int, crew_model: str, available_models: list, iteration: int) -> list:
    print(f"Generating crew for {mission_name}...")
    # Use gpt-4o-mini for crew generation as a consistent baseline utility
    generation_model = "gpt-4.1-mini"
    prompt = INITIAL_CREW_GENERATION_PROMPT.format(mission_name=mission_name, crew_size=crew_size)
    
    generation_logger = PromptLogger(mission_name, iteration, "CrewGeneration", generation_model)
    
    while True:
        try:
            response_json = get_llm_response(generation_model, prompt, temperature=0.5, json_mode=True, logger=generation_logger)
            crew_data = json.loads(response_json)["crew"]
            
            crew = []
            for i, member_data in enumerate(crew_data):
                if crew_model == "mixed":
                    model_for_agent = available_models[i % len(available_models)]
                else:
                    model_for_agent = crew_model
                
                crew.append(CrewAgent(
                    name=member_data["name"],
                    background=member_data["background"],
                    profile=member_data["profile"],
                    model=model_for_agent,
                    mission_name=mission_name,
                    iteration=iteration
                ))
            print("Crew generated successfully.")
            return crew
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            print(f"Error generating crew, retrying... Error: {e}")
            time.sleep(5)