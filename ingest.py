
import shutil
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# --------------------------------
# CONFIGURATION
# --------------------------------

DATA_DIR = Path("data")
DB_DIR = "./chroma_db"

COLLECTION_NAME = "company_hr_documents"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# STEP 1: LOAD DOCUMENTS
# --------------------------------

def load_documents():

    documents = []

    for file_path in DATA_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        if suffix == ".pdf":

            loader = PyPDFLoader(str(file_path))

            documents.extend(loader.load())

        elif suffix == ".txt":

            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

            documents.extend(loader.load())

    if not documents:
        raise ValueError(
            "No PDF or TXT documents found in data folder."
        )

    print(f"Loaded {len(documents)} document pages/files")

    return documents


# --------------------------------
# STEP 2: SPLIT DOCUMENTS
# --------------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=700,

        chunk_overlap=120,

        separators=["\n\n", "\n", ".", " ", ""]

    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks")

    return chunks


# --------------------------------
# STEP 3: INITIALIZE EMBEDDINGS
# --------------------------------

def create_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )
    return embeddings


# --------------------------------
# STEP 4: STORE IN CHROMADB
# --------------------------------

def create_vector_database(chunks, embeddings):

    # Remove old database when rebuilding.
    # This prevents duplicate data during re-ingestion.

    if Path(DB_DIR).exists():

        shutil.rmtree(DB_DIR)

    vectorstore = Chroma.from_documents(

        documents=chunks,

        embedding=embeddings,

        collection_name=COLLECTION_NAME,

        persist_directory=DB_DIR

    )

    print("Vector database created successfully!")

    print(
        f"Total stored chunks: {vectorstore._collection.count()}"
    )

    return vectorstore


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    documents = load_documents()

    chunks = split_documents(documents)

    embeddings = create_embedding_model()

    create_vector_database(
        chunks,
        embeddings
    )
