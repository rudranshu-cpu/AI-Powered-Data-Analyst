
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the project folder
load_dotenv(dotenv_path=".env", override=True)

# Read API key
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("ERROR: API key not found!")
else:
    print("API key detected successfully!")

    try:
        client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model="gpt-4.1-mini",
            input="Say Hello! My AI Data Analyst is working."
        )

        print("\nAPI RESPONSE:")
        print(response.output_text)

    except Exception as e:
        print("API Error:", e)
