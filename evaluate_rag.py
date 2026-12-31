
import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset
from ragas.run_config import RunConfig

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness
)

from rag_app import ask_question
from evaluation_dataset import evaluation_questions


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing in .env")


# --------------------------------------------------
# 2. Initialize Groq evaluator LLM
# --------------------------------------------------

print("Initializing Groq evaluator...")

groq_llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY,
    timeout=400,

)

evaluator_llm = LangchainLLMWrapper(groq_llm)



# --------------------------------------------------
# 3. Initialize Hugging Face embeddings
# --------------------------------------------------

print("Initializing evaluation embeddings...")

hf_embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    hf_embeddings
)


# --------------------------------------------------
# 4. Generate RAG responses
# --------------------------------------------------

print("\nGenerating RAG responses...")

evaluation_records = []

for item in evaluation_questions:

    question = item["user_input"]
    reference = item["reference"]

    print(f"\nQuestion: {question}")

    rag_result = ask_question(question)

    answer = rag_result["answer"]
    contexts = rag_result["contexts"]

    if not isinstance(contexts, list) or not contexts:
        raise ValueError(
            f"Retrieved contexts are missing for: {question}"
        )

    if not answer or not answer.strip():
        raise ValueError(
            f"Generated response is empty for: {question}"
        )

    evaluation_records.append({
        "user_input": question,
        "retrieved_contexts": contexts,
        "response": answer,
        "reference": reference
    })


# --------------------------------------------------
# 5. Create Ragas dataset
# --------------------------------------------------

dataset = Dataset.from_list(evaluation_records)

print("\nDataset columns:")
print(dataset.column_names)


# --------------------------------------------------
# 6. Configure Ragas metrics
# --------------------------------------------------

metrics = [
    Faithfulness(llm=evaluator_llm),
    ResponseRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
         strictness=1
    ),

    LLMContextPrecisionWithReference(
        llm=evaluator_llm
    ),

    LLMContextRecall(
        llm=evaluator_llm
    ),

    AnswerCorrectness(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )
]

print("\n========== REQUEST INVESTIGATION ==========")

print("Total evaluation questions:", len(evaluation_records))

total_contexts = sum(
    len(record["retrieved_contexts"])
    for record in evaluation_records
)

print("Total retrieved contexts:", total_contexts)

for index, record in enumerate(evaluation_records, start=1):
    print(
        f"Question {index}: "
        f"{len(record['retrieved_contexts'])} contexts"
    )

print("Total metrics:", len(metrics))


# --------------------------------------------------
# 7. Run Ragas evaluation
# --------------------------------------------------

run_config = RunConfig(
    max_workers=2,
    timeout=300,
    max_retries=2
)

print("\nStarting Ragas evaluation...")

results = evaluate(
    dataset=dataset,
    metrics=metrics,
    raise_exceptions=True,
    show_progress=True,
    run_config=run_config
)




# --------------------------------------------------
# 8. Convert results into DataFrame
# --------------------------------------------------

results_df = results.to_pandas()

print("\n========== EVALUATION RESULTS ==========")

print(results_df.to_string(index=False))


# --------------------------------------------------
# 9. Check missing metric scores
# --------------------------------------------------

print("\n========== MISSING SCORE CHECK ==========")

metric_columns = [
    metric.name for metric in metrics
]

for column in metric_columns:
    if column in results_df.columns:
        missing_count = results_df[column].isna().sum()
        print(
            f"{column}: {missing_count} missing scores"
        )
    else:
        print(f"Metric column not found: {column}")


# --------------------------------------------------
# 10. Save evaluation report
# --------------------------------------------------

output_file = "ragas_evaluation_results.csv"

results_df.to_csv(
    output_file,
    index=False
)

print(f"\nEvaluation completed.")
print(f"Report saved to: {output_file}")
