from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)
x=llm.invoke("Write a poem about the moon in the style of Shakespeare.")
print(x.content)