"""
🚦 Algerian Traffic Law Chatbot
================================
A RAG-based chatbot for answering questions about Algerian traffic laws.

Tech Stack:
- Chat: Groq (Llama 3.3 70B)
- Embeddings: Jina AI
- Vector DB: FAISS
- UI: Streamlit
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

from src.config import Config
from src.embeddings import JinaEmbeddings


# ─────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────
st.set_page_config(
    page_title="قانون المرور الجزائري",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ─────────────────────────────────────
# CUSTOM STYLES
# ─────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(90deg, #f55036 0%, #6366f1 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .main-header p {
        color: #f1f1f1;
        margin-top: 0.5rem;
        font-size: 1.1rem;
    }
    
    /* RTL Support */
    .rtl {
        direction: rtl;
        text-align: right;
    }
    
    /* Chat messages */
    .stChatMessage {
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    
    /* Info box */
    .info-box {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────
# LOAD RESOURCES
# ─────────────────────────────────────
@st.cache_resource
def load_resources():
    """Load configuration and vector database."""
    config = Config()
    
    # Validate configuration
    missing = config.validate()
    if missing:
        return None, None, f"missing_{missing[0].lower()}"
    
    # Check database exists
    if not config.VECTOR_DB_PATH.exists():
        return None, None, "db_missing"
    
    # Load embeddings and database
    embeddings = JinaEmbeddings(
        api_key=config.JINA_API_KEY,
        model=config.MODEL_EMBEDDING
    )
    
    db = FAISS.load_local(
        str(config.VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    return db, config, "ok"


# ─────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────
def main():
    """Main application entry point."""
    
    # Header
    st.markdown("""
        <div class="main-header">
            <h1>🚦 قانون المرور الجزائري</h1>
            <p>⚡ Groq Llama 3.3 70B + Jina AI Embeddings</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load resources
    db, config, status = load_resources()
    
    # Handle errors
    if status != "ok":
        if status == "db_missing":
            st.error("❌ Vector database not found!")
            st.info("Run the ingestion script first:")
            st.code("python src/ingest.py", language="bash")
        else:
            st.error(f"❌ Configuration error: {status}")
        return
    
    # Initialize LLM
    llm = ChatOpenAI(
        model=config.MODEL_CHAT,
        openai_api_key=config.GROQ_API_KEY,
        openai_api_base=config.GROQ_BASE_URL,
        temperature=0.3
    )
    
    # Initialize session state
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
    
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": "مرحباً! 👋 أنا مساعدك الذكي لقانون المرور الجزائري. اسألني أي سؤال!"
        }]
    
    # Create QA chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 5}),
        memory=st.session_state.memory,
        return_source_documents=True,
        output_key="answer"
    )
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(
                f'<div class="rtl">{message["content"]}</div>',
                unsafe_allow_html=True
            )
    
    # Chat input
    if prompt := st.chat_input("اكتب سؤالك هنا... 💬"):
        # Display user message
        st.chat_message("user").markdown(
            f'<div class="rtl">{prompt}</div>',
            unsafe_allow_html=True
        )
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🔍 جاري البحث..."):
                try:
                    response = qa_chain.invoke({"question": prompt})
                    answer = response["answer"]
                    
                    st.markdown(
                        f'<div class="rtl">{answer}</div>',
                        unsafe_allow_html=True
                    )
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })
                    
                except Exception as e:
                    st.error(f"❌ حدث خطأ: {str(e)}")


if __name__ == "__main__":
    main()
