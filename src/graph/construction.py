import networkx as nx
import streamlit as st
from src.utils.kpi_tracker import measure_time, read_docx, sanitized_text

@st.cache_data(show_spinner=False)
@measure_time
def Graph_construction_vectoring(file_bytes: bytes, table_name: str, _db, _e5_model, _nlp):
    graph = nx.DiGraph()
    progress_bar = st.progress(0, text="Initializing processing...")
    text_content = read_docx(file_bytes)
    text = sanitized_text(text_content)
    clean_text = _nlp(text)
    sentences = [sent.text.strip() for sent in clean_text.sents if sent.text.strip()]
    
    num_of_sentences = 5 
    chunk_overlap = 1 
    step = num_of_sentences - chunk_overlap
    raw_chunks = [] 
    
    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i : i + num_of_sentences]
        chunk_text = " ".join(chunk_sentences)
        raw_chunks.append(chunk_text)
        
    total_chunks = len(raw_chunks)
    if total_chunks == 0:
        if progress_bar:
            progress_bar.empty()
        return table_name, graph, 0 

    chunks = [f"passage: Document: {table_name} | Chunk: {idx + 1} \n\n{chunk}" for idx, chunk in enumerate(raw_chunks)]
    vectors = []
    batch_size = 32
    
    for i in range(0, total_chunks, batch_size):
        batch = chunks[i : i + batch_size]
        batch_vectors = _e5_model.encode(batch, normalize_embeddings=True)
        vectors.extend(batch_vectors.tolist())
        if progress_bar:
            processed = min(i + batch_size, total_chunks)
            pct = int((processed / total_chunks) * 70)
            progress_bar.progress(pct, text=f"Generating embeddings ({processed}/{total_chunks} chunks)...")

    record = [{"id": idx, "text": chunk_text, "vector": vec} for idx, (chunk_text, vec) in enumerate(zip(raw_chunks, vectors))]
    graph_tuples = [(chunk_text, idx) for idx, chunk_text in enumerate(raw_chunks)]
    
    table = _db.create_table(table_name, data=record, mode="overwrite")
    table.create_fts_index("text", replace=True)

    def add_graph_entity(g, node_name, chunk_id, **kwargs):
        if not g.has_node(node_name):
            g.add_node(node_name, chunk_ids=set(), **kwargs)
        else:
            if "chunk_ids" not in g.nodes[node_name]:
                g.nodes[node_name]["chunk_ids"] = set()
        g.nodes[node_name]["chunk_ids"].add(chunk_id)

    for idx, (doc, chunk_id) in enumerate(_nlp.pipe(graph_tuples, as_tuples=True, batch_size=16)):
        for ent in doc.ents:
            entity_text = ent.text.strip()
            if entity_text:
                add_graph_entity(graph, entity_text, chunk_id, label=ent.label_)
        for token in doc:
            if "subj" in token.dep_:
                subj = token.text.strip()
                if not subj:
                    continue
                verb = token.head.lemma_.lower()
                objs = [child.text.strip() for child in token.head.children if "obj" in child.dep_]   
                for obj in objs:
                    add_graph_entity(graph, subj, chunk_id, type="entity")
                    add_graph_entity(graph, obj, chunk_id, type="entity")
                    graph.add_edge(subj, obj, relation=verb) 
        if progress_bar:
            processed = idx + 1
            pct = 70 + int((processed / total_chunks) * 30)
            progress_bar.progress(min(pct, 100), text=f"Extracting graph relations ({processed}/{total_chunks})...")

    if progress_bar:
        progress_bar.empty()
    return table_name, graph, total_chunks