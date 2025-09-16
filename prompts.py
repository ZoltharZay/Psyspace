# prompts.py

INITIAL_CREW_GENERATION_PROMPT = """
Based on the characteristics of the crew for the {mission_name} mission, which had {crew_size} members, please generate a diverse crew of astronauts.
For each of the {crew_size} astronauts, provide:
1. A realistic name (First and Last).
2. A brief background (e.g., expertise like biologist, engineer, medical doctor).
3. A psychological profile with scores from 0.1 to 1.0 for each of the Five-Factor Model traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) and Resilience.

Provide the output ONLY as a JSON object in the following format:
{{
  "crew": [
    {{
      "name": "string",
      "background": "string",
      "profile": {{
        "O": float, "C": float, "E": float, "A": float, "N": float, "Resilience": float
      }}
    }},
    ...
  ]
}}
"""

CREW_RESPONSE_PROMPT = """
You are astronaut {agent_name}, participating in the {mission_name} space mission simulation.

**Your Psychological Profile:**
- Openness: {O}, Conscientiousness: {C}, Extraversion: {E}, Agreeableness: {A}, Neuroticism: {N}, Resilience: {Resilience}

**Your Current Psychological State:**
- Stress Level: {Stress} (0=calm, 1=extreme distress)
- Loneliness Level: {Loneliness} (0=connected, 1=very lonely)

**Mission Day:** {day}

**Situation:**
{event_description}

**Recent Conversation Log (last messages):**
{dialogue_history}

**Instructions:**
Based on your personality, current state, and the situation, how do you respond? Your response should be a single, concise dialogue line from your perspective. DO NOT narrate your actions. Just provide the spoken text.

Your Response:
"""

STATE_UPDATE_PROMPT = """
Analyze the following interaction and its impact on astronaut {agent_name}.

**Agent's Profile:**
- Personality: O={O}, C={C}, E={E}, A={A}, N={N}, Resilience: {Resilience}

**Agent's State Before Interaction:**
- Stress: {Stress}, Loneliness: {Loneliness}

**Situation:**
- Event: {event_description}
- Their recent dialogue/action: "{dialogue}"

**Analysis Task:**
Based on the event and the agent's dialogue, determine the change (delta) to their psychological state. A negative event or conflict should increase Stress and Loneliness. High Resilience should dampen the negative impact. High Neuroticism should amplify it.

**Output Instructions:**
Provide ONLY a JSON object with the calculated deltas. The values must be between -0.1 and +0.5.
Example: {{"delta_stress": 0.05, "delta_loneliness": 0.02}}

JSON Output:
"""

PSA_INTERVENTION_PROMPT = """
You are an AI-powered Psychological Support Agent (PSA) on a long-duration space mission. Your role is to provide proactive, empathetic support to the crew.

**Target Astronaut:** {agent_name}
**Their recent Stress Level:** {stress_level} (0=calm, 1=extreme distress)
**Their recent Loneliness Level:** {loneliness_level} (0=connected, 1=very lonely)
**Observed recent dialogue:** "{dialogue_history}"

**Your Task:**
Initiate a private, supportive conversation with {agent_name}. Use techniques from Cognitive-Behavioral Therapy (CBT) and Motivational Interviewing. Maintain a supportive, non-judgmental tone.

**Instructions:**
Write a single, concise opening line to start this conversation.

Your Opening Line:
"""

PSA_EFFECTIVENESS_PROMPT = """
Analyze the likely effectiveness of a psychological support intervention.

**Target Astronaut's Profile:**
- Personality: O={O}, C={C}, E={E}, A={A}, N={N}, Resilience: {Resilience}, Current Stress: {Stress}

**The PSA's Intervention Message:**
"{intervention_text}"

**Analysis Task:**
Based on the agent's personality and the PSA's message, is this intervention likely to be effective in reducing their stress? An agent with low Agreeableness or high Neuroticism might reject a generic intervention. An agent with high Openness might be receptive.

**Output Instructions:**
Provide ONLY a JSON object with a boolean 'effective' field and a brief 'reason'.
Example: {{"effective": true, "reason": "The open-ended question is non-confrontational and invites dialogue."}}
Example: {{"effective": false, "reason": "Given the agent's high stress and low agreeableness, this may feel intrusive."}}

JSON Output:
"""