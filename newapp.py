## RAG Q&A Conversation With PDF Including Chat History
## Modified: auto-session on launch + top-K retrieved docs viewer

import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os
import json
import uuid
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ─── Session persistence helpers ───────────────────────────────────────────────

SESSIONS_FILE = "sessions_store.json"  # flat file acting as backend

def load_sessions_metadata() -> dict:
    """Load session metadata (id → label) from disk."""
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_sessions_metadata(meta: dict):
    """Persist session metadata to disk."""
    with open(SESSIONS_FILE, "w") as f:
        json.dump(meta, f, indent=2)

def create_new_session() -> str:
    """Create a new session, persist it, and return its id."""
    session_id = str(uuid.uuid4())[:8]          # short readable id
    label = f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    meta = load_sessions_metadata()
    meta[session_id] = label
    save_sessions_metadata(meta)
    return session_id

# ─── Initialise in-memory chat store ───────────────────────────────────────────

if "store" not in st.session_state:
    st.session_state.store = {}

# Auto-create a session the very first time the app loads
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = create_new_session()

# ─── Streamlit UI ──────────────────────────────────────────────────────────────

st.title("Conversational RAG With PDF Uploads and Chat History")
st.write("Upload PDFs and chat with their content")

# ── Sidebar: session management ────────────────────────────────────────────────
with st.sidebar:
    st.header("Sessions")

    if st.button("➕ New Session"):
        st.session_state.current_session_id = create_new_session()
        st.rerun()

    sessions_meta = load_sessions_metadata()

    if sessions_meta:
        session_options = list(sessions_meta.keys())
        session_labels  = [sessions_meta[s] for s in session_options]

        # Pre-select the current session in the dropdown
        current_idx = (
            session_options.index(st.session_state.current_session_id)
            if st.session_state.current_session_id in session_options
            else 0
        )

        selected_label = st.selectbox(
            "Previous sessions",
            options=session_labels,
            index=current_idx,
        )
        selected_id = session_options[session_labels.index(selected_label)]

        if selected_id != st.session_state.current_session_id:
            st.session_state.current_session_id = selected_id
            st.rerun()
    else:
        st.info("No previous sessions.")

    st.divider()
    st.caption(f"Active session: `{st.session_state.current_session_id}`")

# ── Main area ──────────────────────────────────────────────────────────────────

api_key = st.text_input("Enter your Groq API key:", type="password")

if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

    session_id = st.session_state.current_session_id
    top_k = st.number_input(
    "K (Top retrieved chunks)", min_value=1, max_value=20, value=3, step=1
)

    uploaded_files = st.file_uploader(
        "Choose PDF file(s)", type="pdf", accept_multiple_files=True
    )

    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            temppdf = f"./temp_{uploaded_file.name}"  # unique per file
            with open(temppdf, "wb") as f:
                f.write(uploaded_file.getvalue())
            loader = PyPDFLoader(temppdf)
            documents.extend(loader.load())

        # Split + embed
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=5000, chunk_overlap=500
        )
        splits = text_splitter.split_documents(documents)
        st.session_state.vectorstore = Chroma.from_documents(
        documents=splits, embedding=embeddings)
        #vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = st.session_state.vectorstore.as_retriever( search_type="mmr",          # Maximum Marginal Relevance
                            search_kwargs={"k": top_k, "fetch_k": top_k * 3})

        # ── Chains ────────────────────────────────────────────────────────────

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise.\n\n{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(
            history_aware_retriever, question_answer_chain
        )

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

        # ── Question input ────────────────────────────────────────────────────

        user_input = st.text_input("Your question:")

        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}},
            )
            st.write("**Assistant:**", response["answer"])

            with st.expander("Chat history"):
                for msg in session_history.messages:
                    role = "🧑 You" if msg.type == "human" else "🤖 Assistant"
                    st.markdown(f"**{role}:** {msg.content}")

        # ── Top-K retrieved documents viewer ─────────────────────────────────

        st.divider()
        st.subheader("🔍 View Top-K Retrieved Documents")

        col1, col2 = st.columns([1, 3])
        with col1:
            top_k = st.number_input(
                "K", min_value=1, max_value=20, value=3, step=1,
                help="Number of top retrieved chunks to display"
            )
        with col2:
            query_for_retrieval = st.text_input(
                "Query for retrieval (leave blank to reuse last question)",
                key="retrieval_query",
            )

        if st.button("📄 Show Top-K Retrieved Chunks"):
            q = query_for_retrieval.strip() or (user_input or "")
            if not q:
                st.warning("Enter a question above or type a query in the box.")
            else:
                # Temporarily set k on the retriever
                retriever.search_kwargs["k"] = int(top_k)
                retrieved_docs = retriever.invoke(q)

                st.markdown(f"### Top {len(retrieved_docs)} chunks for: *\"{q}\"*")
                for i, doc in enumerate(retrieved_docs, 1):
                    meta = doc.metadata
                    source = meta.get("source", "unknown")
                    page   = meta.get("page", "?")
                    with st.expander(f"Chunk {i} — Source: `{source}` | Page: {page}"):
                        st.markdown(doc.page_content)

else:
    st.warning("Please enter the Groq API key")
