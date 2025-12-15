import os
import streamlit as st
import shutil
from tools import create_db, load_vector_db
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


OLLAMA_MODEL = os.getenv('OLLAMA_MODEL')
OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL')
VECTOR_DB_DIR = os.getenv('VECTOR_DB_DIR')


st.set_page_config(page_title="RAG Locale", page_icon="📄", layout="wide")

# LLM initialization
try:
    llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
    st.session_state["llm_ready"] = True
except Exception as e:
    st.error(f"Errore di connessione a Ollama LLM: {e}")
    st.session_state["llm_ready"] = False


def _on_rm_error(func, path, exc_info):
    """Try to fix permission errors and retry removal."""
    try:
        os.chmod(path, 0o700)
        func(path)
    except Exception as e:
        print(f"Failed to remove {path}: {e}")
        raise


def clear_db():
    """Remove database folder."""

    # 1. Close Chroma connection (if exists)
    if "vector_db" in st.session_state and st.session_state["vector_db"] is not None:
        # ChromaDB does not have a standard 'close()' method like other DBs,
        # but we can try to dereference it or manage its closure (if implemented).
        # In most cases, direct file removal is the only way.
        # To minimize risks, first remove the reference from Streamlit state.
        st.session_state["vector_db"] = None

    if os.path.exists(VECTOR_DB_DIR):
        try:
            shutil.rmtree(VECTOR_DB_DIR, onerror=_on_rm_error)
            print(f"Folder {VECTOR_DB_DIR} removed.")
        except PermissionError as pe:
            st.error(f"Insufficient privileges to remove the folder: {pe}")
            print(f"rmtree error: {pe}")
            return
        except Exception as e:
            st.error(f"Error while removing the DB folder: {e}")
            print(f"rmtree error: {e}")
            return
        
    # Prevent the app from immediately reloading/creating the DB on rerun
    st.session_state["vector_db"] = None
    st.session_state["skip_load_db"] = True    

    st.session_state.messages = []
    st.rerun()

# SIDEBAR AND FILE UPLOAD
with st.sidebar:
    st.title("📂 Document Management")

    # Database reset button
    if st.button("🗑️ Reset/Delete Current Database"):
        clear_db()
        st.success("Database and chat reset!")

    st.markdown("---")

    # File upload (supports multiple files)
    uploaded_files = st.file_uploader(
        "Upload your PDF files (up to 5 at a time)", 
        type=["pdf"], 
        accept_multiple_files=True
    )

    if uploaded_files:
        temp_dir = "temp_pdfs"
        os.makedirs(temp_dir, exist_ok=True)

        file_paths = []
        for uploaded_file in uploaded_files:
            # Temporarily save the uploaded files
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(file_path)

        if st.button("➡️ Process and Build Database"):
            with st.spinner("Creating Vector Database..."):
                # Call the function from tools.py
                vector_db = create_db(file_paths)
                st.session_state["vector_db"] = vector_db
            st.success("Database successfully created! You can chat now.")


# --- MAIN CHAT LOGIC ---
st.title("🧠 Chat with Your Private Documents (Local RAG)")
st.caption("Powered by Llama 3 and your RTX 3080.")

# 1. State initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    if st.session_state.get("skip_load_db"):
        st.session_state["vector_db"] = None
    else:
        st.session_state["vector_db"] = load_vector_db()

# 2. View chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. User Input Handling
if prompt := st.chat_input("Ask something to your documents..."):
    # Check that the LLM and DB are ready
    if not st.session_state["llm_ready"]:
        st.error("The AI engine (Ollama) is not ready.")
        st.stop()
        
    if st.session_state["vector_db"] is None:
        st.warning("Please upload PDF documents and press 'Process' to create the database before chatting.")
        st.stop()

    # Display the user's prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # === RAG CHAIN WITH LCEL ===
    # 1. Define the Retriever (The part that searches the documents)
    retriever = st.session_state["vector_db"].as_retriever(search_kwargs={"k": 5})

    # 2. Define the System Prompt (Instructions for Llama 3)
    # We pass the context and the question to the model
    template = """Rispondi alla domanda basandoti solo sul seguente contesto. 
    Se non trovi la risposta nel contesto, dì onestamente che non hai informazioni.
    
    Contesto: {context}
    
    Domanda: {question}"""
    
    prompt_rag = ChatPromptTemplate.from_template(template)

    # 3. Costruisci la Catena RAG con LCEL
    # A. Prendi la domanda (RunnablePassthrough)
    # B. Recupera il contesto dal Retriever
    # C. Inserisci il contesto e la domanda nel Prompt
    # D. Invia il Prompt a Llama 3 (llm)
    # E. Fai il parsing della risposta (StrOutputParser)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt_rag
        | llm
        | StrOutputParser()
    )

    # Get the response from the RAG chain
    with st.chat_message("assistant"):
        with st.spinner("Searching and reasoning with LCEL..."):
            # Execute the RAG chain
            response = rag_chain.invoke(prompt) # The question is passed as input
            
            # Formatting and display
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})