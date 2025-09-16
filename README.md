# PsySpace: A Multi-Agent LLM Framework for Simulating Space Mission Psychology

**PsySpace** is a computational framework that uses Large Language Model (LLM) agents to simulate emergent psychological and social dynamics of astronaut crews on long-duration space missions. This repo provides a low-cost "wind tunnel" for space psychology research: study crew cohesion, conflict, and test AI-driven psychological support systems.

This repository contains the full source code to run PsySpace simulations and a comprehensive analysis suite to evaluate results, as described in our accompanying research paper.

---

## ✨ Features

* **Psychologically-Grounded Agents:** LLM-powered agents with static personality profiles (Five-Factor Model) and dynamic psychological states (Stress, Loneliness) that evolve over time.
* **Data-Driven Scenarios:** Simulation environments based on real-world analog missions like **Mars-500** and **HI-SEAS**, featuring both scheduled and random events.
* **Interactive AI Support:** A specialized **Psychological Support Agent (PSA)** that monitors the crew and provides context-aware, therapeutic interventions.
* **Mixed Model Crews:** Run simulations with homogeneous crews (same LLM) or heterogeneous crews (mix of LLMs).
* **Comprehensive Analysis Suite:** Scripts for automated statistical analysis (including bootstrapping) and publication-quality figure generation.

---

## 📂 Project Structure

```text
psyspace_project/
├── main.py                   # Main script to run simulations
├── agents.py                 # Defines the CrewAgent and PSAgent classes
├── environment.py            # Contains mission plans and event data
├── llm_api.py                # Handles all interactions with LLM APIs (OpenAI, Ollama)
├── prompts.py                # Stores all prompt templates for the LLMs
├── evaluation.py             # Manages data logging during simulation
├── prompts_logger.py         # Logs all raw prompts and responses
├── neurips_suite_final.py    # Comprehensive script for all data analysis
├── results/                  # Directory for simulation output (created automatically)
├── analysis_output/          # Directory for analysis figures (created automatically)
└── README.md                 # This file
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and navigate into the project directory:

```bash
git clone https://github.com/your-username/psyspace.git
cd psyspace
```

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# or Windows (cmd.exe)
venv\Scripts\activate

pip install -r requirements.txt
```

> The `requirements.txt` should contain the main Python dependencies needed for simulation and analysis (example below).

**NLTK note:** The analysis scripts may require the NLTK VADER lexicon. The scripts will attempt to download it automatically at first run, or you can run:

```python
import nltk
nltk.download('vader_lexicon')
```

---

### 2. Configuration

Create a `.env` file in the project root to store API credentials required by `llm_api.py`:

```text
# .env
OPENAI_API_KEY="your_openai_api_key_here"
# Add other provider keys as required, e.g. OLLAMA_API_KEY, GEMMA_API_KEY, etc.
```

Ensure `.env` is included in `.gitignore` to avoid committing secrets.

---

### 3. Running a Simulation

Use `main.py` to run simulations. It accepts the following command-line arguments:

* `--crew-model` : **(Required)** LLM for crew agents. Options: `gpt-4o-mini`, `gemma3`, `qwen3`, `mixed`
* `--psa-model` : **(Required)** LLM for the PSA
* `--mission` : **(Required)** Mission scenario. Options: `hi-seas-1`, `hi-seas-2`, `hi-seas-4`, `mars-500`
* `--iterations` : (Optional) Number of full simulation runs. Default: `1`
* `--enable-psa` : (Optional flag) If present, enables PSA interventions. Otherwise runs without PSA.

**Example** — run 10 iterations of HI-SEAS IV with a mixed crew and PSA:

```bash
python main.py --crew-model mixed --psa-model gpt-4.1-mini --mission hi-seas-4 --iterations 10 --enable-psa
```

Outputs (CSV, JSON, and prompt logs) are saved under `results/`, organized by model and PSA condition.

---

## 📊 Analyzing the Results

After simulations finish, run the analysis suite (`neurips_suite_final.py`) to process results and generate figures.

1. Ensure outputs are stored as:
   `results/[model_name]/[psa_status]/...`

2. Execute the analysis script:

```bash
python dynamic_analysis.py
```

The script discovers available models and missions, runs analyses (including bootstrapping), and writes figures and summaries to `analysis_output/`.

---


## ⚙️ Example `.env` 

```text
# .env (example)
OPENAI_API_KEY="sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
# OTHERS:
# OLLAMA_API_KEY="..."
# GEMMA_API_KEY="..."
```

---

## 🔧 Tips & Troubleshooting

* If LLM requests fail, check your API keys and rate limits.
* If NLTK/VADER errors occur, run `nltk.download('vader_lexicon')`.
* If file paths differ, inspect `main.py` and `neurips_suite_final.py` for path constants.
* Log files and raw prompts are saved in `results/` for reproducibility and debugging.

---

