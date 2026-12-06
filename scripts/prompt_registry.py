import os  # Standard library module for reading environment variables
import mlflow  # MLflow client for experiment tracking and prompt registry access
from pathlib import Path  # Cross-platform filesystem path handling
from dotenv import load_dotenv  # Loads key-value pairs from a .env file into os.environ
from langchain_groq import ChatGroq  # LangChain wrapper for chatting with models hosted on Groq

# Load variables from a .env file (searches current and parent directories by default)
load_dotenv()

# Retrieve the Groq API key from the environment; ChatGroq also reads GROQ_API_KEY automatically
groq_api_key = os.getenv("GROQ_API_KEY")

# Log a quick sanity check so you know whether the key is available before making API calls
print(f"Groq API key loaded: {'Yes' if groq_api_key else 'No'}")

# Fetch version "1" of the registered prompt named "FAQ-BOT1" from the MLflow Prompt Registry
# (uses MLFLOW_TRACKING_URI from the environment)
prompt = mlflow.genai.load_prompt("prompts:/FAQ-BOT1/1")

# Initialize the Groq chat model client with the target model ID
model = ChatGroq(
    model="openai/gpt-oss-120b"
)

# Inject "What is deep learning?" into the prompt template, then send it to the model
response = model.invoke(prompt.format(question="What is deep learning?"))

# Print the text content of the model's response
print(response.content)