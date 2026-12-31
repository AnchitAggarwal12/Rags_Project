
from ragas.metrics import ResponseRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
import os
import asyncio

class ResponseData(BaseModel):
    response: str


load_dotenv()

# 1. Configure evaluator LLM
groq_llm = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

evaluator_llm = LangchainLLMWrapper(groq_llm)

# 2. Configure existing embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    embedding_model
)

# 3. Create Response Relevancy metric
metric = ResponseRelevancy(
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    strictness=3
)

# 4. Your actual evaluation example
user_question = "What is the work from home policy?"

generated_answer = (
    "Employees can work from home up to "
    "2 days per week with manager approval."
)

async def debug():

    # Generate hypothetical questions from the answer
    result = await metric.question_generation.generate(
    llm=evaluator_llm,
    data=ResponseData(
        response=generated_answer
    )
)

    print("\nGenerated questions:")
    print(result)

    questions = [result.question]
        

    # Generate embeddings
    texts = [user_question] + questions

    vectors = await evaluator_embeddings.embed_texts(texts)

    original_vector = vectors[0]

    print("\nIndividual similarities:")

    similarities = []

    for question, vector in zip(questions, vectors[1:]):

        dot_product = sum(
            a * b for a, b in zip(original_vector, vector)
        )

        norm_a = sum(a * a for a in original_vector) ** 0.5
        norm_b = sum(b * b for b in vector) ** 0.5

        similarity = dot_product / (norm_a * norm_b)

        similarities.append(similarity)

        print(f"\nQuestion: {question}")
        print(f"Similarity: {similarity:.4f}")

    if similarities:
        print(
            "\nAverage similarity:",
            sum(similarities) / len(similarities)
        )

asyncio.run(debug())
