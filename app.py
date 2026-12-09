import os
os.environ["HF_HUB_OFFLINE"] = "1"

import re
import spacy
import psutil
import lancedb
import streamlit as st
from sentence_transformers import SentenceTransformer
from flashrank import Ranker
from llama_cpp import Llama
from llama_cpp.llama_cache import LlamaRAMCache

# Import modular components
from src.config import (
    LLM_MODAL, E5_MODAL, LANCE_DB, RERANKER_CACHE, LLM_CTX, LLM_N_BATCH,
    LLM_CACHE_BYTES, OPTIMUM_THREADS, RETRIEVAL_TOP, RETRIEVAL_TOP_FINAL,
    RETRIEVAL_TOP_THRESHOLD, RETRIEVAL_MEDIAN_THRESHOLD
)
from src.utils.kpi_tracker import CacheKPItracker, measure_time
from src.graph.construction import Graph_construction_vectoring
from src.retrieval.pipeline import Retrieval_cache
from src.llm.generator import LLM_Response

st.set_page_config(page_title="Natural Language Document Assistant", layout="wide")

tracker = CacheKPItracker()

@st.cache_resource(show_spinner=False)
@measure_time
def load_resources():
    db = lancedb.connect(LANCE_DB)
    e5_model = SentenceTransformer(E5_MODAL)
    reranker_model = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=RERANKER_CACHE)
    nlp = spacy.load("en_core_web_sm")
    llm = Llama(
        model_path=LLM_MODAL,
        n_ctx=LLM_CTX,
        n_threads=OPTIMUM_THREADS,
        n_threads_batch=OPTIMUM_THREADS,
        n_batch=LLM_N_BATCH,
        verbose=False
    )
    llm_cache = LlamaRAMCache(capacity_bytes=LLM_CACHE_BYTES)
    llm.set_cache(llm_cache)
    return db, e5_model, reranker_model, nlp, llm, llm_cache 

db, e5_model, reranker_model, nlp, llm, llm_cache = load_resources()

if "prompt_cache_obj" not in st.session_state:
    st.session_state.prompt_cache_obj = llm_cache 

st.header("Natural Language Document Assistant")
st.markdown(
    """
    <style>
    div[data-testid="stColumn"]:nth-child(6) { background-color : #E4E8EB; }
    div[data-testid="stColumn"]:nth-of-type(2) { background-color: #E4E8EB; padding: 1.25rem; }
    </style> 
    """,
    unsafe_allow_html=True
)

col_left, col_right = st.columns([1, 1.2], gap="medium") 

with col_left:
    uploaded_file = st.file_uploader("Upload a Word Document", type=["docx"])

    with st.form("Query search", clear_on_submit=False, enter_to_submit=False):
        query = st.text_input("Ask a question", key="document_query_input")
        submit_btn = st.form_submit_button("search", type="secondary")

    if uploaded_file:
        file_stem = os.path.splitext(uploaded_file.name)[0]
        file_name = re.sub(r'[^a-zA-Z0-9_]', '_', file_stem).strip('_')
        file_id = f"doc_{uploaded_file.size}{file_name}"
        file_bytes = uploaded_file.getvalue()
        table_name = f"doc_{file_name}"

        # Only process if this is a newly uploaded file
        if st.session_state.get("current_file_id") != file_id:
            with st.status("processing document...", expanded=True, type="compact") as status:
                table_name, graph, total_chunks = Graph_construction_vectoring(
                    file_bytes=file_bytes,
                    table_name=table_name,
                    _db=db,
                    _e5_model=e5_model,
                    _nlp=nlp
                )  
                st.caption("Successfully loaded index to LanceDB")
                status.update(label="document Ready!", state="complete")
                st.session_state.current_file_id = file_id
                st.session_state.current_file = uploaded_file
                st.session_state.current_table = table_name
                st.session_state.knowledge_graph = graph
    else:
        st.caption("Ask queries when you upload a file..")
        st.session_state.current_file_id = None
        st.session_state.current_file = None
        st.session_state.current_table = None
        st.session_state.knowledge_graph = None
    
with col_right:
    st.subheader("Answers To queries")
    no_context_response = "Your given document does not has the needed information!"
    
    if "llm_main_response" not in st.session_state:
        st.session_state.llm_main_response = None
    if "messages" not in st.session_state:
        st.session_state.messages = [] 
    
    if query and submit_btn:
        st.session_state.messages.clear()
        
        # Proper check for an active processed file
        if st.session_state.get("current_file") and st.session_state.get("current_table"):
            with st.status("Searching document...", type="compact") as status:
                table_name = st.session_state.get("current_table")
                table = db.open_table(table_name)
                graph = st.session_state.get("knowledge_graph", None)
                
                top_candidates, is_valid, top_score, median_score, graph_output, query = Retrieval_cache(
                    query=query, table=table, nlp=nlp, e5_model=e5_model, reranker_model=reranker_model,
                    graph=graph, tracker=tracker, top_k=RETRIEVAL_TOP,
                    final_top_k=RETRIEVAL_TOP_FINAL, top_threshold=RETRIEVAL_TOP_THRESHOLD,
                    median_threshold=RETRIEVAL_MEDIAN_THRESHOLD
                )
                
                if not is_valid:
                    st.markdown(f"Query: {query}")
                    status.update(label="No relevant context", state='error', expanded=True)
                    st.warning(no_context_response)
                    st.session_state.llm_main_response = None
                else:
                    status.update(label="processing retrieved text...", state='complete')     
                    
            if is_valid:
                st.markdown(f"Query: {query}")
                answer = st.write_stream(
                    LLM_Response(user_query=query, top_candidates=top_candidates, llm_model=llm, graph_output=graph_output, is_followup=False)
                )
                context = "\n\n---\n\n".join([res["text"] for res in top_candidates])
                st.session_state.llm_main_response = {
                    "query": query,
                    "answer": answer,
                    "chunks": top_candidates,
                    "context": context,
                    "median": median_score
                }
        else:
            st.warning("Your document was not found please try to upload a document first!")
            st.stop()

    if st.session_state.get("llm_main_response"):
        if not (query and submit_btn):
            st.markdown(f"Query: {st.session_state.llm_main_response.get('query')}")
            st.markdown(f"Answer: {st.session_state.llm_main_response.get('answer')}")
            
        with st.expander("Chunks referred for main response"):
            st.caption(f"Response score median: {st.session_state.llm_main_response['median']:.4f}")
            for c in st.session_state.llm_main_response['chunks']:
                st.info(f"Score: {c['rerank_score']:.4f} | Chunk: {c['id']} \n\n{c['text']}")
    else:
        st.caption("Information for your queries is given here")
        
    if st.session_state.get("llm_main_response"):
        st.divider()
        st.subheader("Follow-up Chat.")
        chat_container = st.container()
        
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
        if follow_up := st.chat_input("Ask further queries...", key="followup_query_input"):
            with chat_container:
                st.chat_message("user").markdown(follow_up)
                st.session_state.messages.append({"role": "user", "content": follow_up})
                
                with st.chat_message("assistant"):
                    with st.status("Searching document...", type="compact") as status:
                        table_name = st.session_state.get("current_table")
                        table = db.open_table(table_name)
                        graph = st.session_state.get("knowledge_graph", None)
                        
                        top_candidates, is_valid, top_score, median_score, graph_output, query = Retrieval_cache(
                            query=follow_up, table=table, nlp=nlp, e5_model=e5_model, reranker_model=reranker_model,
                            graph=graph, tracker=tracker, top_k=RETRIEVAL_TOP,
                            final_top_k=RETRIEVAL_TOP_FINAL, top_threshold=RETRIEVAL_TOP_THRESHOLD,
                            median_threshold=RETRIEVAL_MEDIAN_THRESHOLD
                        )
                        
                        if not is_valid:
                            status.update(label=no_context_response, state='error', expanded=True)
                            st.stop()
                        else:
                            status.update(label="processing retrieved text...", state='running')
                            
                    if not is_valid:
                        st.markdown(no_context_response)
                        st.session_state.messages.append({"role": "assistant", "content": no_context_response})
                    else:
                        answer = st.write_stream(
                            LLM_Response(user_query=follow_up, top_candidates=top_candidates, llm_model=llm, graph_output=graph_output, is_followup=True)
                        )
                        st.session_state.messages.append({"role": "assistant", "content": answer}) 

with col_left: 
    with st.expander("Resource Analysis", expanded=True):
        process = psutil.Process(os.getpid())
        ram_mb = process.memory_info().rss / (1024 * 1024)
        st.write(f"Ram used: {ram_mb:.1f} MB")