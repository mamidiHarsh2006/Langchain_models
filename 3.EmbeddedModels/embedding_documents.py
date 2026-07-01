from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents=["Delhi is the capital of India","Mumbai is the financial capital of India","Kolkata is the cultural capital of India","Chennai is the capital of Tamil Nadu","Bangalore is the IT hub of India"]


vector = embeddings.embed_documents(documents)

print(len(vector))
print(vector[:10])