from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # reads your API key from .env

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
response = llm.invoke("Explain autosomal dominant inheritance in one sentence.")
print(response.text)