import os
import psutil
from pathlib import Path
from dotenv import load_dotenv

# Load configuration from .env file
ENV_PATH = Path(r"D:/Project/Files and project software/Projects/Cs tech/knowledge graph Rag.env")
load_dotenv(dotenv_path=ENV_PATH)

# Path Settings
LLM_MODAL = os.getenv("LLM_MODAL")
E5_MODAL = os.getenv("E5_MODAL")
LANCE_DB = os.getenv("LANCE_DB")
RERANKER_CACHE = os.getenv("RERANKER_CACHE")

# Search & Retrieval Parameters
THRESHOLD_FUZZY: float = float(os.getenv("THRESHOLD_FUZZY", "85.0"))
THRESHOLD_SEMANTIC: float = float(os.getenv("THRESHOLD_SEMANTIC", "0.82"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
RETRIEVAL_MAX_HOPS: int = int(os.getenv("RETRIEVAL_MAX_HOPS", "1"))
RETRIEVAL_TOP: int = int(os.getenv("RETRIEVAL_TOP", "15"))
RETRIEVAL_TOP_FINAL: int = int(os.getenv("RETRIEVAL_TOP_FINAL", "6"))
RETRIEVAL_TOP_THRESHOLD: float = float(os.getenv("RETRIEVAL_TOP_THRESHOLD", "0.60"))
RETRIEVAL_MEDIAN_THRESHOLD: float = float(os.getenv("RETRIEVAL_MEDIAN_THRESHOLD", "0.35"))
CACHE_RETRIEVAL_SIZE: int = int(os.getenv("CACHE_RETRIEVAL_SIZE", "200"))

# LLM Generation Parameters
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "600"))
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_CACHE_BYTES: int = int(os.getenv("LLM_CACHE", str(2 * 1024 * 1024 * 1024)))
LLM_CTX: int = int(os.getenv("LLM_CTX", "2048"))
LLM_N_BATCH: int = int(os.getenv("LLM_N_BATCH", "512"))

# Thread Allocation Logic
THREAD_OVERRIDE = int(os.getenv("THREAD_OVERRIDE", "0"))
RESERVED_PHYSICAL_CORES = int(os.getenv("RESERVED_PHYSICAL_CORES", "1"))

def get_optimal_threads() -> int:
    if THREAD_OVERRIDE > 0:
        return THREAD_OVERRIDE
    physical_cores = psutil.cpu_count(logical=False)
    if physical_cores:
        return max(1, physical_cores - RESERVED_PHYSICAL_CORES)
    logical_cores = os.cpu_count() or 4
    return max(1, (logical_cores // 2) - RESERVED_PHYSICAL_CORES)

OPTIMUM_THREADS = get_optimal_threads()