# Import the MLflow client/API library (used here for GenAI prompt registry operations)
import mlflow

# Local MLflow tracking server (HTTP)
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Or a local SQLite database file
# mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Or a PostgreSQL database (DSN)
# mlflow.set_tracking_uri("postgresql://user:password@localhost:5432/mlflow")

# Or a local directory path
# mlflow.set_tracking_uri("./mlruns")

# Define a multi-line prompt template string.
# `{{ question }}` is a template variable (placeholder) that can be populated dynamically at runtime.
prompt_v1 = """
you are a helpful assistant who answers the provided question concisely and precisely.
Question: {{ question }}
"""

# Register version 1 of the prompt in the MLflow Prompt Registry.
# - `name`: Identifier for the prompt family in the registry.
# - `template`: The raw prompt text containing placeholders.
# - `commit_message`: A human-readable note describing what changed in this version (note the typo in "varsion").
mlflow.genai.register_prompt(
    name="FAQ-BOT1",
    template=prompt_v1,
    commit_message="varsion 1 prompt",
)

# Load a specific version of a registered prompt using the `prompts:/<name>/<version>` URI scheme.
# Note: This points to "FAQ-BOT", whereas line 10 registered "FAQ-BOT1".
prompt = mlflow.genai.load_prompt("prompts:/FAQ-BOT/1")

# Substitute `question` into `{{ question }}` inside the loaded prompt template and print the result.
print(prompt.format(question="What is deep learning?"))