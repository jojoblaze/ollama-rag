import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

VECTOR_DB_DIR = os.getenv('VECTOR_DB_DIR')
EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME')

def create_db(file_paths: list):
    """
    Load files, create embeddings, and save them in the local vector database.
    """
    if not os.path.exists(VECTOR_DB_DIR):
        os.makedirs(VECTOR_DB_DIR)
        print(f"Directory {VECTOR_DB_DIR} created.")

    # 1. Caricamento dei documenti
    print("--- Loading and splitting documents... ---")
    all_documents = []
    for path in file_paths:
        try:
            loader = PyPDFLoader(path)
            # Load content and add metadata (file name)
            all_documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading file {path}: {e}")
            continue

        if not all_documents:
            print("No valid documents found. Please check the provided files.")
            return None
        
    # 2. Text splitting
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    splits = text_splitter.split_documents(all_documents)

    # 3. Embeddings
    print("--- Creating Embeddings... ---")
    embedding_function = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # 4. Creation and persistence of the vector database
    # Overwrite the content if the directory exists
    print(f"--- Saving to {VECTOR_DB_DIR}... ---")
    vector_db = Chroma.from_documents(
        documents=splits,
        embedding=embedding_function,
        persist_directory=VECTOR_DB_DIR
    )
    print("--- Vector database successfully saved! ---")
    
    return vector_db

def load_vector_db():
    """
    Load local vector database if it exists.
    """
    if not os.path.exists(VECTOR_DB_DIR):
        print("No vector database found. Please create the database first.")
        return None

    print(f"--- Loading vector database from {VECTOR_DB_DIR}... ---")
    embedding_function = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vector_db = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_function,
    )
    print("--- Vector database successfully loaded! ---")
    return vector_db

