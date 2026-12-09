# hello.py - checks that the API key works and Gemini responds.
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads .env and puts GEMINI_API_KEY into the environment

# The client picks up GEMINI_API_KEY from the environment,
# so the key never appears in our code.
client = genai.Client()

# The model name lives in .env so we can change it without editing code.
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

response = client.models.generate_content(
    model=model_name,
    contents="In one sentence, what is pandas used for?",
)

print(response.text)

# Token counts: you'll use these in Phase 4 to estimate cost and size per question.
usage = response.usage_metadata
print("Tokens used:", usage.prompt_token_count, "in /", usage.candidates_token_count, "out")