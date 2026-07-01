from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

text = "What is the capital of India?"

vector = embeddings.embed_query(text)

print(str(vector))

# from langchain_openai import OpenAIEmbeddings
# from dotenv import load_dotenv
# load_dotenv()
# embeddings = OpenAIEmbeddings(model="text-embedding-3-large",dimensions=32)
# x=embeddings.embed_query("Delhi is the capital of India")
# print(str(x))

# import os
# from dotenv import load_dotenv
# from langchain_google_genai import GoogleGenerativeAIEmbeddings

# load_dotenv()

# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/text-embedding-004",
#     google_api_key=os.getenv("GOOGLE_API_KEY")
# )

# vector = embeddings.embed_query("Delhi is the capital of India")

# print(len(vector))
# print(vector[:10])
