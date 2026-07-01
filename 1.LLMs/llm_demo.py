from langchain_openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="gpt-3.5-turbo-instruct"
)

response = llm.invoke("Write a poem about the moon.")
print(response)