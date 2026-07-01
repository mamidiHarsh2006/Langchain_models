from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline

pipe = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=100,
    temperature=0.7,
    do_sample=True,
    return_full_text=False,
)

llm = HuggingFacePipeline(pipeline=pipe)

print(llm.invoke("<|user|>\nWhat is the capital of India?\n<|assistant|>\n"))