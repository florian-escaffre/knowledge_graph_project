import streamlit as st
import asyncio
import cognee
from cognee import SearchType

DATASET = "engipedia2_test"

def extract_answer(result) -> str:
    answers = []
    for item in result:
        content = item.get("search_result", item) if isinstance(item, dict) else item
        if isinstance(content, (list, tuple)):
            answers.extend(str(c) for c in content)
        else:
            answers.append(str(content))
    return "\n".join(answers).strip() or "(no answer)"

async def query_cognee(user_prompt: str, search_type: SearchType, top_k: int):
    result = await cognee.search(
        query_text=user_prompt,
        query_type=search_type,
        datasets=[DATASET],
        top_k=top_k,
    )
    return extract_answer(result)

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.subheader("Paramètres")
    search_type_name = st.selectbox(
        "SearchType",
        options=[
            "GRAPH_COMPLETION",
            "HYBRID_COMPLETION",
            "RAG_COMPLETION",
        ],
        index=0,
    )
    search_type = getattr(SearchType, search_type_name)
    top_k = st.slider("top_k", 1, 50, 15)

# ── UI principale ─────────────────────────────────────────────────────
st.title("Chat GraphRAG")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Pose ta question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans le graphe..."):
            answer = asyncio.run(query_cognee(prompt, search_type, top_k))
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})