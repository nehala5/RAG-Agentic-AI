import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

class GroqLLM:
    def __init__(self, api_key=None, model_id="llama-3.3-70b-versatile"):
        """Initialize the Groq model."""
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API Key not found. Set GROQ_API_KEY env var or pass it to the constructor.")
        
        # Initialize the Groq client
        self.client = Groq(api_key=self.api_key)
        self.model_id = model_id

    def generate_answer(self, query, context_chunks):
        """Generate an answer based on context and query."""
        context_text = "\n\n".join(context_chunks)
        
        prompt = f"""
You are an AI Digital Twin Assistant. Your goal is to provide accurate, grounded answers based ONLY on the provided context.
If the answer is not in the context, say that you don't have enough information.

CONTEXT:
{context_text}

USER QUERY:
{query}

ANSWER:
"""
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=self.model_id,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Error in GroqLLM: {str(e)}"

if __name__ == "__main__":
    # Test (requires API KEY)
    try:
        llm = GroqLLM()
        print(f"LLM initialized with Groq model: {llm.model_id}")
        res = llm.generate_answer("What is a digital twin?", ["A digital twin is a virtual model of a process, product or service."])
        print(f"Response: {res}")
    except Exception as e:
        print(f"LLM init failed: {e}")
