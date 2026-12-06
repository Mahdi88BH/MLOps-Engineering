import os  # Standard library module for reading environment variables
from pathlib import Path  # Cross-platform filesystem path handling (unused in current snippet)
from dotenv import load_dotenv  # Loads key-value pairs from a .env file into os.environ
from langchain_groq import ChatGroq  # LangChain wrapper for chatting with models hosted on Groq
import mlflow  # MLflow client for experiment tracking, tracing, and prompt registry access
from mlflow.genai import scorer  # Decorator for defining custom GenAI evaluation scorers

# Load variables from a .env file (searches current and parent directories by default)
load_dotenv()

# Retrieve the Groq API key from the environment; ChatGroq also reads GROQ_API_KEY automatically
groq_api_key = os.getenv("GROQ_API_KEY")

# Log a quick sanity check so you know whether the key is available before making API calls
print(f"Groq API key loaded: {'Yes' if groq_api_key else 'No'}")

# Earlier standalone prompt-loading and single-question test code (commented out):
# prompt = mlflow.genai.load_prompt("prompts:/FAQ-BOT1/1")
# model = ChatGroq(model="openai/gpt-oss-120b")
# response = model.invoke(prompt.format(question="What is deep learning?"))
# print(response.content)

# Set or create the MLflow experiment where evaluation runs, traces, and scores are stored
# (note the spelling "Framwork" in the experiment name).
mlflow.set_experiment("Prompt Evaluation Framwork")


def predict_fn(question):
  """Generate a response for `question` using a versioned prompt and a Groq chat model."""
  # Load version 2 of the registered prompt "FAQ-BOT" from the MLflow Prompt Registry.
  # Ensure "FAQ-BOT" version 2 exists in the store pointed to by `MLFLOW_TRACKING_URI`.
  prompt = mlflow.genai.load_prompt("prompts:/FAQ-BOT/2")

  # Instantiate the Groq chat model client for generating the candidate answer.
  # Creating `model` outside `predict_fn` avoids re-initializing the client per row.
  model = ChatGroq(model="openai/gpt-oss-120b")

  # Format the prompt template with `question` and send it to the Groq model.
  output = model.invoke(prompt.format(question=question))

  # Return the text string from the LangChain AIMessage response.
  return output.content


# Evaluation dataset: each record pairs `inputs` (fed into `predict_fn`) with
# `expectations` (reference values such as `expected_response` used during scoring).
data = [{
    "inputs": {"question": "who invented telephone?"},
    "expectations": {"expected_response": "Alexander Graham Bell"},
}]


# Define a custom deterministic scorer using `@scorer`.
# MLflow passes `inputs`, `outputs` (from `predict_fn`), and `expectations` from each row.
@scorer
def exact_match(inputs, outputs, expectations):
  """Check whether the model output matches `expected_response` character-for-character."""
  match1 = outputs == expectations["expected_response"]
  return match1


# Configure scorers to evaluate every prediction:
# 1. `Correctness`: LLM judge using a Groq model to grade factual alignment with expectations.
# 2. `Guidelines`: Named LLM judge checking whether the response meets a custom rule.
# 3. `exact_match`: Custom Python function checking exact string equality.
scorers = [
    mlflow.genai.scorers.Correctness(model="groq:/openai/gpt-oss-20b"),
    mlflow.genai.scorers.Guidelines(
        model="groq:/openai/gpt-oss-20b",
        name="is_professional",
        guidelines="The answer should be Very long",
    ),
    exact_match,
]

# Execute the GenAI evaluation across `data`, compute all scorer results,
# and log metrics, traces, and outputs to the active MLflow experiment.
mlflow.genai.evaluate(data=data, scorers=scorers, predict_fn=predict_fn)