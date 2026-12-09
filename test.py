import os
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from flashrank import Ranker
from llama_cpp import Llama

load_dotenv("knowledge graph Rag.env")

print("1. Testing E5 Embeddings...")
e5 = SentenceTransformer(os.getenv("E5_MODAL"))
print("   E5 Loaded Successfully!")

print("2. Testing FlashRank Reranker...")
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=os.getenv("RERANKER_CACHE"))
print("   FlashRank Loaded Successfully!")

print("3. Testing Llama GGUF...")
llm = Llama(model_path=os.getenv("LLM_MODAL"), n_ctx=512, verbose=False)
print("   Llama 3.2 Loaded Successfully!")

print("\n All models loaded from local directory!")
