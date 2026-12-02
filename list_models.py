# list_models.py - prints model names your key can use for text generation.
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

names = []
for m in client.models.list():
    actions = m.supported_actions or []
    if "generateContent" in actions:
        names.append(m.name.replace("models/", ""))

# Show flash models first, since they're the fast and cheap ones.
for name in sorted(names, key=lambda n: ("flash" not in n, n)):
    print(name)