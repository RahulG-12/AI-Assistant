import streamlit as st
from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Annotated

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.mongodb import MongoDBSaver

from langchain_core.messages import HumanMessage
from pymongo import MongoClient


# =========================
# LOAD ENV
# =========================
load_dotenv()


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AI Assistant",
    page_icon="✨",
    layout="wide"
)


# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.title("💬 AI Assistant")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Conversation History")

    if "messages" in st.session_state:
        for msg in st.session_state.messages[-6:]:
            role = "🧑" if msg["role"] == "user" else "🤖"
            st.write(f"{role} {msg['content'][:40]}...")


# =========================
# PREMIUM CSS
# =========================
st.markdown("""
<style>

.stApp {
    background: radial-gradient(circle at 20% 20%, #0f172a, #020617 70%);
    color: white;
    font-family: "Inter", sans-serif;
}

.block-container {
    max-width: 900px;
    margin: auto;
}

.title {
    font-size: 52px;
    font-weight: 700;
    text-align: center;
    margin-top: 60px;
    margin-bottom: 25px;
    background: linear-gradient(90deg,#38bdf8,#6366f1,#8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.user-bubble {
    background: linear-gradient(135deg,#2563eb,#1d4ed8);
    padding: 16px 20px;
    border-radius: 18px;
    margin: 12px 0;
    color: white;
    font-size: 16px;
    box-shadow: 0px 4px 25px rgba(37,99,235,0.35);
}

.ai-bubble {
    background: rgba(15,23,42,0.6);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    padding: 16px 20px;
    border-radius: 18px;
    margin: 12px 0;
    color: #e2e8f0;
    font-size: 16px;
    box-shadow: 0px 4px 25px rgba(0,0,0,0.4);
}

.input-wrapper {
    border-radius: 22px;
    padding: 18px;
    background: rgba(2,6,23,0.8);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
    box-shadow: 0px 10px 50px rgba(0,0,0,0.6);
    margin-top: 20px;
}

.input-wrapper:focus-within {
    border: 1px solid #6366f1;
    box-shadow: 0px 0px 30px rgba(99,102,241,0.5);
}

.stChatInput textarea {
    background: transparent !important;
    color: white !important;
    border-radius: 16px !important;
    border: 1px solid #334155 !important;
    min-height: 80px !important;
    font-size: 16px !important;
    padding: 14px !important;
}

</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================
st.markdown('<div class="title">Ask me anything</div>', unsafe_allow_html=True)


# =========================
# LLM
# =========================
@st.cache_resource
def get_llm():
    return init_chat_model(
        model="gpt-4.1-mini",
        model_provider="openai"
    )


llm = get_llm()


# =========================
# STATE
# =========================
class State(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: State):
    response = llm.invoke(state.get("messages"))
    return {"messages": [response]}


# =========================
# GRAPH
# =========================
@st.cache_resource
def get_graph():

    graph_builder = StateGraph(State)

    graph_builder.add_node("chatbot", chatbot)
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)

    client = MongoClient("mongodb://localhost:27017")

    checkpointer = MongoDBSaver(
        client=client,
        db_name="langgraph_db",
        collection_name="checkpoints"
    )

    graph = graph_builder.compile(checkpointer=checkpointer)

    return graph


graph = get_graph()


config = {
    "configurable": {
        "thread_id": "premium_user"
    }
}


# =========================
# SESSION
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# DISPLAY CHAT
# =========================
for msg in st.session_state.messages:

    if msg["role"] == "user":
        st.markdown(
            f'<div class="user-bubble">{msg["content"]}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="ai-bubble">{msg["content"]}</div>',
            unsafe_allow_html=True
        )


# =========================
# INPUT AREA
# =========================
st.markdown('<div class="input-wrapper">', unsafe_allow_html=True)

user_input = st.chat_input("Type your message...")

st.markdown('</div>', unsafe_allow_html=True)


# =========================
# RESPONSE
# =========================
if user_input:

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    st.markdown(
        f'<div class="user-bubble">{user_input}</div>',
        unsafe_allow_html=True
    )

    response_container = st.empty()
    final_response = ""

    for chunk in graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        stream_mode="values"
    ):
        ai_msg = chunk["messages"][-1].content
        final_response = ai_msg

        response_container.markdown(
            f'<div class="ai-bubble">{final_response}▌</div>',
            unsafe_allow_html=True
        )

    response_container.markdown(
        f'<div class="ai-bubble">{final_response}</div>',
        unsafe_allow_html=True
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": final_response}
    )