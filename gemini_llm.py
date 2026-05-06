from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

class GeminiLLM:
    def __init__(self, api_key=None):
        """Initialize the Gemini model using the new google-genai SDK."""
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google API Key not found. Set GOOGLE_API_KEY env var or pass it to the constructor.")
        
        # Debug: Print key format (safely)
        print(f"Using API Key starting with: {self.api_key[:4]}... and ending with: ...{self.api_key[-4:]}")
        
        # Initialize the new Client
        self.client = genai.Client(api_key=self.api_key)
        # Using gemini-2.0-flash-lite as a lightweight alternative
        self.model_id = 'gemini-2.0-flash-lite'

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
            # Call generate_content
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt
            )
            return response.text
        except Exception as e:
            # Fallback or detailed error
            return f"Error in GeminiLLM: {str(e)}"

if __name__ == "__main__":
    # Test (requires API KEY)
    try:
        llm = GeminiLLM()
        print("LLM initialized with google-genai.")
        res = llm.generate_answer("What is a digital twin?", ["A digital twin is a virtual model of a process, product or service."])
        print(f"Response: {res}")
    except Exception as e:
        print(f"LLM init failed: {e}")
