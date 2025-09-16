# evaluation.py

import json
import os
import pandas as pd
from datetime import datetime

class SimulationLogger:
    def __init__(self, mission_name, crew_model, iteration):
        self.log = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename_prefix = f"{mission_name}_{crew_model}_iter{iteration}_{timestamp}"
        
        if not os.path.exists("results"):
            os.makedirs("results")

    def log_day(self, day, event, dialogue, crew_states):
        log_entry = {
            "day": day,
            "event_type": event["type"],
            "event_description": event["description"],
            "dialogue": dialogue,
            "agent_states": crew_states
        }
        self.log.append(log_entry)

    def save_results(self):
        json_filepath = os.path.join("results", f"{self.filename_prefix}.json")
        csv_filepath = os.path.join("results", f"{self.filename_prefix}.csv")

        with open(json_filepath, 'w') as f:
            json.dump(self.log, f, indent=2)
        print(f"\nFull simulation log saved to: {json_filepath}")

        detailed_data = []
        for entry in self.log:
            day = entry["day"]
            event_type = entry["event_type"]
            for agent_name, state in entry["agent_states"].items():
                row = {
                    "Day": day,
                    "Agent_Name": agent_name,
                    "Event_Type": event_type,
                    **state
                }
                detailed_data.append(row)
        
        if not detailed_data:
            print("Warning: No data to save to CSV.")
            return

        df = pd.DataFrame(detailed_data)
        
        profile_cols = ['O', 'C', 'E', 'A', 'N', 'Resilience']
        state_cols = ['Stress', 'Loneliness']
        id_cols = ['Day', 'Agent_Name', 'Event_Type']
        ordered_cols = id_cols + state_cols + profile_cols
        df = df[ordered_cols]
        
        df.to_csv(csv_filepath, index=False)
        print(f"Detailed individual agent data saved to: {csv_filepath}")