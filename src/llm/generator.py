import time
import streamlit as st
from typing import Generator, Any
from src.config import LLM_MAX_TOKENS, LLM_TEMPERATURE

def LLM_Response(
    user_query: str,
    top_candidates: list[dict[str, Any]],
    llm_model: Any,
    graph_output: str | None = None,
    is_followup: bool = False,
    max_tokens=LLM_MAX_TOKENS,
    temperature=LLM_TEMPERATURE
) -> Generator[str, None, None]:
    start_time = time.perf_counter()
    Max_content_chars = 3000 * 4
    
    context_text = "\n\n---\n\n".join([res["text"] for res in top_candidates])
    if len(context_text) > Max_content_chars:
        context_text = context_text[:Max_content_chars] + "\n...[Truncated]"
        
    if graph_output:
        context_text += f"\n\nEntity Relationships:\n{graph_output}"
        
    user_prompt = f"context:\n{context_text}\n\nQuery:{user_query}"

    if is_followup:
        system_prompt = "Answer these follow-up queries that relate to your responses.Also ignore any direct contradictions to well-established facts."
        main_query = st.session_state.llm_main_response.get("query", "")
        main_answer = st.session_state.llm_main_response.get("answer", "")
        llm_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": main_query},
            {"role": "assistant", "content": main_answer},
            {"role": "user", "content": user_prompt}
        ]
    else:
        system_prompt = "Answer the question based on the provided Context and ignore any direct contradictions to well-established facts."
        llm_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
    output_llm = llm_model.create_chat_completion(
        messages=llm_messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True
    )
    
    # yield "Answer: "
    try:
        for chunk in output_llm:
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta: 
                yield delta 
    finally:
        elapsed = time.perf_counter() - start_time
        print(f"[LLM_Response] Executed in {elapsed:.4f} seconds")