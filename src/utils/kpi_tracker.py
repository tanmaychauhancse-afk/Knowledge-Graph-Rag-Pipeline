import os
import re
import io
import time
import psutil
import docx
import streamlit as st
from collections import deque
from functools import wraps

def measure_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time
        print(f"[{func.__name__}] Executed in {elapsed:.4f} seconds")
        return result
    return wrapper

class CacheKPItracker:
    def __init__(self, max_history=500):
        self.max_history = max_history
        if "cache_hits" not in st.session_state:
            st.session_state.cache_hits = 0 
        if "cache_misses" not in st.session_state:
            st.session_state.cache_misses = 0
        if "cold_latencies" not in st.session_state:
            st.session_state.cold_latencies = deque(maxlen=max_history)
        if "warm_latencies" not in st.session_state:
            st.session_state.warm_latencies = deque(maxlen=max_history)
        if "stage_stats" not in st.session_state:
            st.session_state.stage_stats = {}

    def KPIcall(self, stage_name: str, duration_ms: float, is_hit: bool):
        if stage_name not in st.session_state.stage_stats:
            st.session_state.stage_stats[stage_name] = {"hits": 0, "misses": 0}
        if is_hit:
            st.session_state.cache_hits += 1 
            st.session_state.warm_latencies.append(duration_ms)
            st.session_state.stage_stats[stage_name]["hits"] += 1 
        else:
            st.session_state.cache_misses += 1 
            st.session_state.cold_latencies.append(duration_ms)
            st.session_state.stage_stats[stage_name]["misses"] += 1 

    def getKPI(self) -> dict:
        hits = st.session_state.cache_hits 
        misses = st.session_state.cache_misses
        total_calls = hits + misses 

        hit_ratio = (hits / total_calls) if total_calls > 0.00 else 0.00 
        avg_warm = sum(st.session_state.warm_latencies) / len(st.session_state.warm_latencies) if st.session_state.warm_latencies else 0.00 
        avg_cold = sum(st.session_state.cold_latencies) / len(st.session_state.cold_latencies) if st.session_state.cold_latencies else 0.00

        speed_up = (avg_cold / avg_warm) if avg_warm > 0 else 1.00 
        latency_reduction = (((avg_cold - avg_warm) / avg_cold) * 100) if avg_cold > 0 else 0.00

        process = psutil.Process(os.getpid())
        ram_mb = process.memory_info().rss / (1024 * 1024)

        return { 
            "Total Invocations": total_calls,
            "Cache Hit Ratio": f"{hit_ratio * 100:.1f}%",
            "Avg Cold Latency": f"{avg_cold:.1f} ms",
            "Avg Warm Latency": f"{avg_warm:.1f} ms",
            "Speed-Up factor": f"{speed_up:.1f}x",
            "Latency_reduction": f"{latency_reduction:.1f}%",
            "Ram footprint": f"{ram_mb:.1f} MB",
            "Stage Breakdown": st.session_state.stage_stats,
        }

    def kpi_render(self):
        kpis = self.getKPI()
        c1, c2, c3, c4 = st.columns(4)
        st.write(kpis["Stage Breakdown"])
        c1.metric("Hit ratio", kpis["Cache Hit Ratio"])
        c2.metric("Cold Run", kpis["Avg Cold Latency"])
        c3.metric("Warm Run", kpis["Avg Warm Latency"], delta=kpis["Latency_reduction"])
        c4.metric("Speedup", kpis["Speed-Up factor"])
        st.caption(f"Ram Foot-Print: {kpis['Ram footprint']}")

@st.cache_data(show_spinner=False)
@measure_time
def read_docx(file_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(file_bytes))
    text_block = []
    for p in doc.paragraphs:
        if p.text.strip():
            text_block.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text_block.append(" | ".join(row_text))
    return "\n\n".join(text_block)

@st.cache_data(show_spinner=False)
def sanitized_text(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()