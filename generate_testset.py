
import os
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")

DOCUMENT_PATH = "data/hr_policy.txt"
TESTSET_SIZE = 10
OUTPUT_DIR = Path("generated_data")
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_CSV = OUTPUT_DIR / "synthetic_testset.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. LOAD SOURCE DOCUMENTS
# --------------------------------------------------

def load_documents():
    logger.info("Loading source documents...")
    document_file = Path(DOCUMENT_PATH)
    if not document_file.exists():
        raise FileNotFoundError(
            f"Document not found: {DOCUMENT_PATH}"
        )
    loader = TextLoader(
        str(document_file),
        encoding="utf-8"
    )
    documents = loader.load()
    if not documents:
        raise ValueError("No documents were loaded.")
    logger.info(
        "Successfully loaded %d document(s).",
        len(documents)
    )
    return documents


# --------------------------------------------------
# 4. CONFIGURE GENERATOR LLM
# --------------------------------------------------

def configure_llm():
    logger.info("Configuring Groq LLM...")

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing from your .env file."
        )

    if not GROQ_MODEL:
        raise ValueError(
            "GROQ_MODEL is missing from your .env file."
        )
    groq_llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        api_key=GROQ_API_KEY
    )

    generator_llm = LangchainLLMWrapper(groq_llm)
    return generator_llm


# --------------------------------------------------
# 5. CONFIGURE EMBEDDINGS
# --------------------------------------------------

def configure_embeddings():

    logger.info("Loading Hugging Face embedding model...")

    hf_embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    generator_embeddings = LangchainEmbeddingsWrapper(
        hf_embeddings
    )

    return generator_embeddings


# --------------------------------------------------
# 6. GENERATE SYNTHETIC TESTSET
# --------------------------------------------------

def generate_testset(
    documents,
    generator_llm,
    generator_embeddings
):

    logger.info("Initializing Ragas TestsetGenerator...")

    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings
    )

    logger.info(
        "Generating %d synthetic test samples...",
        TESTSET_SIZE
    )

    testset = generator.generate_with_langchain_docs(
        documents=documents,
        testset_size=TESTSET_SIZE,
        with_debugging_logs=True,
        raise_exceptions=True
    )

    logger.info("Synthetic testset generation completed.")

    return testset


# --------------------------------------------------
# 7. EXPORT TESTSET
# --------------------------------------------------

def export_testset(testset):

    logger.info("Converting generated testset to DataFrame...")

    df = testset.to_pandas()

    if df.empty:
        raise ValueError(
            "Generated testset is empty."
        )

    logger.info(
        "Generated dataset columns: %s",
        list(df.columns)
    )

    # Save the complete Ragas-generated dataset.
    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8"
    )

    logger.info(
        "Complete dataset saved to %s",
        OUTPUT_CSV
    )

    # Check whether the generated dataset has the
    # columns needed for our evaluation pipeline.
    required_columns = {"user_input", "reference"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        logger.warning(
            "Evaluation columns missing: %s. "
            "Inspect the generated dataset before using it.",
            missing_columns
        )
    else:
        # Create a simplified evaluation dataset.
        evaluation_df = df[
            ["user_input", "reference"]
        ].copy()

        evaluation_df.to_csv(
            OUTPUT_DIR / "evaluation_dataset.csv",
            index=False,
            encoding="utf-8"
        )

        logger.info(
            "Evaluation-ready dataset exported successfully."
        )

    print("\nGenerated dataset preview:")
    print(df.head().to_string(index=False))

    print("\nTotal generated samples:", len(df))


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    try:

        documents = load_documents()

        generator_llm = configure_llm()

        generator_embeddings = configure_embeddings()

        testset = generate_testset(
            documents,
            generator_llm,
            generator_embeddings
        )

        export_testset(testset)

        logger.info(
            "Synthetic test data generation completed successfully."
        )

    except Exception as error:

        logger.exception(
            "Synthetic test data generation failed: %s",
            error
        )

        raise


if __name__ == "__main__":
    main()
