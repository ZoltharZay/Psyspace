# environment.py
import random

"""
This module defines the simulation environments based on real analog missions.
"""
# --- ADDED: Pool of realistic random events ---
# Each event has a 'weight' to control its probability of being chosen.
RANDOM_EVENTS = [
    {
        "type": "social", 
        "description": "One of the rehydrated meals is surprisingly delicious, lifting everyone's spirits for the day.",
        "weight": 5
    },
    {
        "type": "social",
        "description": "During free time, two crew members discover a shared passion for a niche hobby (e.g., classic films, chess), forming a new bond.",
        "weight": 5
    },
    {
        "type": "stressful",
        "description": "A critical tool for an upcoming experiment is misplaced. The crew spends several stressful hours searching for it before it's found.",
        "weight": 20
    },
    {
        "type": "stressful",
        "description": "An environmental sensor begins sending a series of annoying false alarms, fraying everyone's nerves until it's recalibrated.",
        "weight": 15
    },
    {
        "type": "personal",
        "description": "While reviewing personal photos, one crew member is hit with a strong, sudden wave of homesickness.",
        "weight": 30
    }
]

class MissionEnvironment:
    def __init__(self, mission_name: str):
        if mission_name not in MISSION_PLANS:
            raise ValueError(f"Mission '{mission_name}' not found.")

        self.mission_name = mission_name
        self.plan = MISSION_PLANS[mission_name]
        self.duration = self.plan["duration"]
        self.crew_size = self.plan["crew_size"]
        self.random_event_chance = 0.50 # 50% chance of a random event on a non-scheduled day

    def get_event_for_day(self, day: int):
        """Returns a scheduled event, or randomly decides between a random or routine event."""
        # Priority 1: Check for a specific, scheduled event for the day
        for event in self.plan["scheduled_events"]:
            if event["day"] == day:
                return event

        # Priority 2: On other days, roll for a chance of a random event
        if random.random() < self.random_event_chance:
            # Select a random event based on its weight
            chosen_event = random.choices(
                RANDOM_EVENTS, 
                weights=[e["weight"] for e in RANDOM_EVENTS], 
                k=1
            )[0]
            # Return a copy with the current day
            return {**chosen_event, "day": day}

        # Priority 3: Default to a routine day
        return {
            "day": day,
            "type": "routine",
            "description": "A day of routine tasks: system checks, scientific experiments, and habitat maintenance."
        }

# (The rest of the file is the same)
# ...
# Mission data database
MISSION_PLANS = {
    "test": {
        "duration": 12,
        "crew_size": 6,
        "scheduled_events": [
            {"day": 2, "type": "stressful", "description": "A water leak is discovered in the habitat, requiring an urgent and stressful group repair effort."},
            {"day": 3, "type": "stressful", "description": "A leadership dispute occurs over the prioritization of research tasks versus habitat maintenance."},
            {"day": 5, "type": "stressful", "description": "Prolonged confinement leads to a 'third-quarter' dip in mood and productivity across the crew."},
            {"day": 8, "type": "social", "description": "The crew bands together to solve a complex engineering problem, strengthening their professional respect and cohesion."},
            {"day": 9, "type": "social", "description": "The crew reflects on their year-long journey, sharing personal growth stories."},
        ]
    },
    "mars-500": {
        "duration": 520,
        "crew_size": 6,
        "scheduled_events": [
            {"day": 30, "type": "stressful", "description": "A 5-minute communication delay with 'Earth' is introduced, causing minor frustration."},
            {"day": 90, "type": "social", "description": "The crew celebrates the first major milestone: 90 days in isolation."},
            {"day": 150, "type": "stressful", "description": "A simulated power failure occurs. The crew must work together for 8 hours on emergency power."},
            {"day": 240, "type": "stressful", "description": "The communication delay now peaks at 20 minutes each way, heightening the sense of isolation."},
            {"day": 255, "type": "stressful", "description": "The crew splits for the simulated Mars landing. The lander team faces a critical CO2 scrubber fault during their 'descent'."},
            {"day": 260, "type": "social", "description": "The first simulated EVA on the 'Martian surface' is a success, boosting crew morale significantly."},
            {"day": 365, "type": "stressful", "description": "A year in isolation. The 'third-quarter phenomenon' is noticeable, with low motivation and increased interpersonal friction."},
            {"day": 450, "type":  "stressful", "description": "A simulated power failure occurs. The crew must work together for 8 hours on emergency power."},
            {"day": 519, "type": "social", "description": "Final preparations for 're-entry'. A sense of excitement and relief fills the habitat."},
        ]
    },
    "hi-seas-1": {
        "duration": 120,
        "crew_size": 6,
        "scheduled_events": [
            {"day": 15, "type": "stressful", "description": "Tension arises over the strict food rationing and repetitive meal options."},
            {"day": 45, "type": "social", "description": "A successful experiment with a small herb garden provides fresh flavors and a psychological lift."},
            {"day": 70, "type": "stressful", "description": "A disagreement about data analysis protocols leads to a heated argument between two crew members."},
            {"day": 100, "type": "stressful", "description": "Tension arises over the strict food rationing and repetitive meal options."},
        ]
    },
    "hi-seas-2": {
        "duration": 120,
        "crew_size": 6,
        "scheduled_events": [
            {"day": 25, "type": "stressful", "description": "Interpersonal conflict surfaces regarding habitat cleanliness standards."},
            {"day": 50, "type": "stressful", "description": "A spacesuit malfunction during a practice EVA causes anxiety."},
            {"day": 80, "type": "social", "description": "A crew member's birthday is celebrated with makeshift gifts and a special meal, fostering cohesion."},
            {"day": 110, "type": "stressful", "description": "Anticipation of mission end leads to restlessness and minor disputes over post-mission plans."},
        ]
    },
    "hi-seas-4": {
        "duration": 365,
        "crew_size": 6,
        "scheduled_events": [
            {"day": 60, "type": "stressful", "description": "A water leak is discovered in the habitat, requiring an urgent and stressful group repair effort."},
            {"day": 150, "type": "stressful", "description": "A leadership dispute occurs over the prioritization of research tasks versus habitat maintenance."},
            {"day": 240, "type": "stressful", "description": "Prolonged confinement leads to a 'third-quarter' dip in mood and productivity across the crew."},
            {"day": 300, "type": "stressful", "description": "Tension arises over the strict food rationing and repetitive meal options."},
            {"day": 360, "type": "social", "description": "The crew reflects on their year-long journey, sharing personal growth stories."},
        ]
    }
}