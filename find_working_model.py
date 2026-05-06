from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

print("Searching for models that support generateContent...")
for m in client.models.list():
    if 'generateContent' in m.supported_actions:
        print(f"ID: {m.name} | Version: {m.version}")
