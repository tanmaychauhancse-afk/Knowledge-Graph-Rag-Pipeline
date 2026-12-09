import time
import numpy as np
import networkx as nx
import streamlit as st
from spellchecker import SpellChecker
from flashrank import RerankRequest

from src.config import (
    RRF_K, RETRIEVAL_MAX_HOPS, RETRIEVAL_TOP, RETRIEVAL_TOP_FINAL,
    RETRIEVAL_TOP_THRESHOLD, RETRIEVAL_MEDIAN_THRESHOLD, CACHE_RETRIEVAL_SIZE
)
from src.utils.kpi_tracker import measure_time
from src.graph.traversal import extract_graph_seed_nodes, node_embeddings

spell = SpellChecker()

def rrf(ranked_lists: list[list[str]], k=RRF_K) -> dict[str, float]:
    rrf_map = {} 
    for ranked_list in ranked_lists:
        for rank, item_id in enumerate(ranked_list, start=1):
            if item_id not in rrf_map:
                rrf_map[item_id] = 0.0 
            rrf_map[item_id] += 1.0 / (k + rank)
    return rrf_map

@measure_time 
def handle_rerank_and_validation(
    query: str, table, nlp, e5_model, reranker_model,
    graph: nx.MultiDiGraph = None,
    max_hops=RETRIEVAL_MAX_HOPS,
    top_k=RETRIEVAL_TOP,
    final_top_k=RETRIEVAL_TOP_FINAL,
    top_threshold=RETRIEVAL_TOP_THRESHOLD,
    median_threshold=RETRIEVAL_MEDIAN_THRESHOLD
):
    doc = nlp.make_doc(query)
    corrected_words = [] 
    t0 = time.perf_counter()
    in_quotes = False
    
    for token in doc:
        if '"' in token.text or '“' in token.text or '”' in token.text:
            in_quotes = not in_quotes
            corrected_words.append(token.text_with_ws)
            continue
        if in_quotes: 
            corrected_words.append(token.text_with_ws)
            continue
        if not token.is_alpha:
            corrected_words.append(token.text_with_ws)
            continue
            
        words = token.text
        words_lower = words.lower()

        if not token.is_oov:
            corrected_words.append(words_lower + token.whitespace_)
        else:
            corrected_text = spell.correction(words)
            final_words = corrected_text if corrected_text else words 
            corrected_words.append(final_words + token.whitespace_)
            
    query = "".join(corrected_words)

    SUMMARY_TRIGGERS = ["summarize", "summary", "overview", "what is this document about", "main points"]
    if any(trigger in query.lower() for trigger in SUMMARY_TRIGGERS):
        all_chunks = table.search().limit(20).to_list()
        summary_chunks = all_chunks if len(all_chunks) <= 8 else all_chunks[:5] + all_chunks[-3:]
        for c in summary_chunks:
            c['rerank_score'] = 1.0
        return summary_chunks, True, 1.0, 1.0, "", query

    t1 = time.perf_counter()
    chunk_graph_scores = {}
    triplets = []
    visited_edges = set() 
    query_vector = e5_model.encode(f"query: {query}", normalize_embeddings=True)

    if graph is not None and graph.number_of_nodes() > 0: 
        node_list, node_matrix = node_embeddings(graph, e5_model)
        seed_node = extract_graph_seed_nodes(
            query=query, query_vector=query_vector, graph=graph,
            node_list=node_list, node_matrix=node_matrix
        )
        if seed_node: 
            undirected_graph = graph.to_undirected()
            MAX_NODE_DEGREE = 15 
            for seed in seed_node:
                if graph.degree(seed) > MAX_NODE_DEGREE:
                    continue
                node_distance = nx.single_source_shortest_path_length(undirected_graph, seed, cutoff=max_hops)
                for node, dist in node_distance.items():
                    decayed_score = 1.0 / (2 ** dist)
                    for cid in graph.nodes[node].get("chunk_ids", []):
                        chunk_graph_scores[cid] = max(chunk_graph_scores.get(cid, 0.0), decayed_score)
                if max_hops > 0:
                    subgraph_nodes = node_distance.keys()
                    subgraph = graph.subgraph(subgraph_nodes)
                    for u, v, data in subgraph.edges(data=True):
                        relation = data.get("relation", "is related to")
                        edge_key = (u, relation, v)
                        if edge_key not in visited_edges:
                            visited_edges.add(edge_key)
                            triplets.append((u, relation, v))

    t2 = time.perf_counter()
    graph_output = "\n".join([f"- **{u}** {rel} **{v}**" for u, rel, v in triplets])
    
    candidate_vectores = table.search(query_type="hybrid").vector(query_vector).text(query).select(["id", "text", "vector"]).limit(top_k).to_list()
    candidate_map = {c["id"]: c for c in candidate_vectores}
    
    missing_graph_ids = sorted(
        [cid for cid in chunk_graph_scores.keys() if cid not in candidate_map],
        key=lambda cid: chunk_graph_scores[cid],
        reverse=True
    )[:8]
    
    graph_finds = [] 
    if missing_graph_ids:
        graph_id = ", ".join(f"'{cid}'" if isinstance(cid, str) else str(cid) for cid in missing_graph_ids)
        table_records = table.search().where(f"id IN ({graph_id})").limit(len(missing_graph_ids)).to_list()
        for rec in table_records:
            graph_finds.append(rec)
            candidate_map[rec["id"]] = rec 

    Lancedb_candidate_finds = candidate_vectores[:8]
    total_candidate_finds = Lancedb_candidate_finds + graph_finds 
    for c in candidate_vectores[8:]:
        if len(total_candidate_finds) >= 12:
            break 
        if c["id"] not in {item["id"] for item in total_candidate_finds}:
            total_candidate_finds.append(c)

    overall_candidates = total_candidate_finds[:12] 
    if not overall_candidates:
        return [], False, 0.0, 0.0, "", query

    t3 = time.perf_counter()
    passages = [{"id": c["id"], "text": str(c["text"])[:350]} for c in overall_candidates]
    rerank_req = RerankRequest(query=str(query), passages=passages)
    results = reranker_model.rerank(rerank_req) 
    t4 = time.perf_counter()
    
    flashrank_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    flashrank_ranked_ids = [res["id"] for res in flashrank_sorted]
    
    graph_sorted_ids = [
        cid for cid, score in sorted(chunk_graph_scores.items(), key=lambda item: item[1], reverse=True)
        if cid in candidate_map
    ]
    
    # Calculate RRF scores and normalize to [0.0, 1.0]
    rrf_map = rrf([flashrank_ranked_ids, graph_sorted_ids], k=RRF_K)
    max_rrf_possible = 2.0 / (RRF_K + 1.0)  # Max theoretical RRF if rank #1 in both lists
    
    for candidate in overall_candidates: 
        raw_rrf = rrf_map.get(candidate["id"], 0.0)
        # Scale score to percentage range
        candidate["rerank_score"] = float(min(1.0, raw_rrf / max_rrf_possible))
        
    reranked_candidates = sorted(overall_candidates, key=lambda x: x["rerank_score"], reverse=True)
    top_candidates = reranked_candidates[:final_top_k] 
    
    top_scores = [c["rerank_score"] for c in top_candidates]
    top_score = float(top_scores[0]) if top_scores else 0.0
    median_score = float(np.median(top_scores)) if top_scores else 0.0
    is_valid = top_score >= top_threshold or median_score >= median_threshold

    print(f"[Spellcheck]: {(t1 - t0) * 1000:.1f}ms")  
    print(f"[Graph Lookup]: {(t2 - t1) * 1000:.1f}ms")
    print(f"[LanceDB Search]: {(t3 - t2) * 1000:.1f}ms")
    print(f"[Flash-Reranker]: {(t4 - t3) * 1000:.1f}ms")

    return top_candidates, is_valid, top_score, median_score, graph_output, query

def Retrieval_cache(
    query: str, table, nlp, e5_model, reranker_model,
    graph=None,
    max_hops=RETRIEVAL_MAX_HOPS,
    top_k=RETRIEVAL_TOP,
    final_top_k=RETRIEVAL_TOP_FINAL,
    top_threshold=RETRIEVAL_TOP_THRESHOLD,
    median_threshold=RETRIEVAL_MEDIAN_THRESHOLD,
    tracker=None,
    max_cache_size=CACHE_RETRIEVAL_SIZE
):
    if "retrieval_cache" not in st.session_state:
        st.session_state.retrieval_cache = {}
        
    table_identifier = getattr(table, "name", str(table))
    cache_key = (table_identifier, query.strip().lower(), max_hops, top_k, final_top_k, top_threshold, median_threshold)
    start_retrieval = time.perf_counter()

    if cache_key in st.session_state.retrieval_cache:
        results = st.session_state.retrieval_cache[cache_key]
        duration_ms = (time.perf_counter() - start_retrieval) * 1000.0
        if tracker:
            tracker.KPIcall(stage_name="Retrieval_and_Rerank", duration_ms=duration_ms, is_hit=True)
        return results
    
    results = handle_rerank_and_validation(
        query=query, table=table, nlp=nlp, e5_model=e5_model, reranker_model=reranker_model,
        graph=graph, max_hops=max_hops, top_k=top_k, final_top_k=final_top_k,
        top_threshold=top_threshold, median_threshold=median_threshold
    )
    duration_ms = (time.perf_counter() - start_retrieval) * 1000.0

    st.session_state.retrieval_cache[cache_key] = results

    if len(st.session_state.retrieval_cache) > max_cache_size:
        oldest_key = next(iter(st.session_state.retrieval_cache))
        del st.session_state.retrieval_cache[oldest_key]
        
    if tracker:
        tracker.KPIcall(stage_name="Retrieval_and_Rerank", duration_ms=duration_ms, is_hit=False)
        
    return results