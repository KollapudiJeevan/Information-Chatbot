from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()  # <-- IMPORTANT

print("Has key:", bool(os.getenv("OPENAI_API_KEY")))
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # pass explicitly is safest

r = client.chat.completions.create(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    messages=[{"role": "user", "content": "Reply with: OK"}],
    max_tokens=5,
    temperature=0
)
print(r.choices[0].message.content)
