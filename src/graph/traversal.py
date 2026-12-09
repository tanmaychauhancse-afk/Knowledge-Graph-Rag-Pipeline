import re
import numpy as np
import networkx as nx
import streamlit as st
from rapidfuzz import fuzz
from src.utils.kpi_tracker import measure_time
from src.config import THRESHOLD_FUZZY, THRESHOLD_SEMANTIC

@st.cache_data(show_spinner=False)
@measure_time
def node_embeddings(_graph, _e5_model):
    node_list = [node for node in _graph.nodes if len(str(node).strip()) >= 2]
    if not node_list:
        return [], np.empty((0, 1024))
    node_text = [f"query: {str(node).lower().strip()}" for node in node_list]
    embeddings = _e5_model.encode(node_text, normalize_embeddings=True)
    embedding_matrix = np.vstack(embeddings)
    return node_list, embedding_matrix

@measure_time
def extract_graph_seed_nodes(
    query: str,
    query_vector: np.ndarray,
    graph,
    node_list: list,
    node_matrix: np.ndarray,
    fuzzy_threshold=THRESHOLD_FUZZY,
    semantic_threshold=THRESHOLD_SEMANTIC
) -> list: 
    seed_nodes = set()
    query_lowered = query.lower()
    
    for node in graph.nodes:
        node_str = str(node).lower().strip()
        if len(node_str) < 2: 
            continue
        if re.search(rf"\b{re.escape(node_str)}\b", query_lowered):
            seed_nodes.add(node)
            
    if len(seed_nodes) < 3: 
        for node in graph.nodes:
            node_str = str(node).lower().strip()
            if len(node_str) < 3 or node in seed_nodes:
                continue
            node_score = fuzz.partial_ratio(node_str, query_lowered)
            if node_score >= fuzzy_threshold:
                seed_nodes.add(node)
                
    if node_matrix.size > 0 and len(seed_nodes) < 5:
        similarities = np.dot(node_matrix, query_vector)
        matches = np.where(similarities > semantic_threshold)[0]
        for idx in matches:
            seed_nodes.add(node_list[idx])
            
    return list(seed_nodes)