
import ollama

MODEL_NAME = "qwen2.5:3b"


def ask_ollama(prompt):
    """
    Send a prompt to the local Ollama model.
    """

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.message.content

    except Exception as e:
        return f"Ollama Error: {str(e)}"


if __name__ == "__main__":

    question = "Explain SQL GROUP BY with an example."

    answer = ask_ollama(question)

    print("\nAI RESPONSE:\n")
    print(answer)
