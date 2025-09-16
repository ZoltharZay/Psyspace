# llm_api.py

import os
import time
import openai
from dotenv import load_dotenv
from prompts_logger import PromptLogger

# Load environment variables from .env file
load_dotenv()

# Configure the primary OpenAI client for official OpenAI models
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    # This is now a warning, as you might only want to use Ollama
    print("Warning: OPENAI_API_KEY not found. Only local Ollama models will be available.")
    primary_openai_client = None
else:
    primary_openai_client = openai.OpenAI(api_key=api_key)

# List of all available models, both OpenAI and Ollama
AVAILABLE_MODELS = {
    # OpenAI Models
    "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
    "gpt-4.1-mini": "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-nano": "gpt-4.1-nano-2025-04-14",
    # Ollama Models
    "gemma3": "gemma3:27b-it-q4_K_M",
    "qwen3": "qwen3:30b-a3b-instruct-2507-q4_K_M",
}

def get_llm_response(model_name: str, prompt: str, temperature: float = 0.7, json_mode: bool = False, logger: PromptLogger = None):
    """
    Gets a response from the specified LLM using an OpenAI-compatible API.
    Routes requests to either the official OpenAI API or a local Ollama server.
    """
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Model '{model_name}' is not available. Choose from {list(AVAILABLE_MODELS.keys())}")

    actual_model_name = AVAILABLE_MODELS[model_name]
    is_ollama_model = ":" in actual_model_name

    # --- MODIFIED: Select the correct client configuration ---
    if is_ollama_model:
        # For Ollama models, create a client pointed at the local server
        client = openai.OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # Required by the library, but Ollama doesn't use it
        )
    else:
        # For official models, use the primary pre-configured client
        if not primary_openai_client:
            raise ValueError(f"Cannot use model '{model_name}' because OPENAI_API_KEY is not configured.")
        client = primary_openai_client
    
    max_retries = 5
    retry_delay = 10  # seconds

    for attempt in range(max_retries):
        try:
            # --- MODIFIED: This API call is now IDENTICAL for both services ---
            response_format = {"type": "json_object"} if json_mode else {"type": "text"}

            completion = client.chat.completions.create(
                model=actual_model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant participating in a simulation."},
                    {"role": "user", "content": prompt}
                ],
                response_format=response_format,
            )
            response_content = completion.choices[0].message.content.strip()

            if logger:
                logger.log(prompt, response_content)

            return response_content

        # This error handling now works for both OpenAI and Ollama through the compatible API
        except openai.RateLimitError as e:
            print(f"Rate limit exceeded. Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(retry_delay)
        except openai.APIError as e:
            print(f"API error: {e}. Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(retry_delay)
        except Exception as e:
            print(f"An unexpected error occurred: {e}. Retrying... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(retry_delay)

    raise Exception("Failed to get a response from the LLM after multiple retries.")