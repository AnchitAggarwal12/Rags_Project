
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()


# --------------------------------
# CONFIGURATION
# --------------------------------

DB_DIR = "./chroma_db"
COLLECTION_NAME = "company_hr_documents"
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)


# --------------------------------
# STEP 1: INITIALIZE EMBEDDINGS
# --------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={
        "device": "cpu"
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# --------------------------------
# STEP 2: CONNECT TO CHROMADB
# --------------------------------

if not os.path.exists(DB_DIR):
    raise FileNotFoundError(
        "ChromaDB not found. Run python ingest.py first."
    )

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR

)


# --------------------------------
# STEP 3: CREATE RETRIEVER
# --------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 4
    }
)


# --------------------------------
# STEP 4: INITIALIZE GROQ
# --------------------------------

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
    max_retries=2
)


# --------------------------------
# STEP 5: RETRIEVE DOCUMENTS
# --------------------------------

def retrieve_context(question):
    retrieved_docs = retriever.invoke(question)
    contexts = [
        doc.page_content
        for doc in retrieved_docs
    ]
    return contexts


# --------------------------------
# STEP 6: GENERATE ANSWER
# --------------------------------

def generate_answer(question, contexts):
    context_text = "\n\n".join(contexts)
    prompt = f"""
    You are a helpful company HR assistant.

    Answer the question using ONLY the
    information provided in the context.

    Instructions:

    1. Do not invent information.
    2. Do not use outside knowledge.
    3. If the answer is not available,
       clearly say that you don't know.
    4. Keep your answer simple and accurate.

    CONTEXT:

    {context_text}

    QUESTION:

    {question}

    ANSWER:
    """
    response = llm.invoke(prompt)
    return response.content


# --------------------------------
# STEP 7: COMPLETE RAG PIPELINE
# --------------------------------

def ask_question(question):
    contexts = retrieve_context(question)
    if not contexts:
        answer = (
            "I could not find relevant information "
            "in the company documents."
        )
    else:

        answer = generate_answer(
            question,
            contexts
        )
    return {
        "question": question,
        "answer": answer,
        "contexts": contexts
    }


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    while True:
        question = input(
            "\nAsk your HR question (type exit to stop): "
        )
        if question.lower() == "exit":
            break
        result = ask_question(question)
        print("\nRETRIEVED CONTEXT:")
        for index, context in enumerate(
            result["contexts"],
            start=1
        ):
            print(f"\nChunk {index}:")
            print(context)
        print("\nGENERATED ANSWER:")
        print(result["answer"])
