import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, FactualCorrectness, LLMContextRecall

from rag import create_vector_store, get_context_details


ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "data" / "evaluation" / "rag_eval_dataset.json"
PROMPT_PATH = ROOT_DIR / "prompts" / "support_prompt.txt"


def main():
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")
    if not api_key or not model_name:
        raise RuntimeError("Set GEMINI_API_KEY and GEMINI_MODEL in the .env file.")

    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    questions = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    vector_store = create_vector_store()
    client = genai.Client(api_key=api_key)

    evaluation_rows = []
    for item in questions:
        question = item["question"]
        context, _, retrieved_contexts = get_context_details(
            vector_store, question
        )
        prompt = prompt_template.format(context=context, question=question)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        if not response.text:
            raise RuntimeError(f"The Gemini model returned no answer for: {question}")

        evaluation_rows.append(
            {
                "user_input": question,
                "retrieved_contexts": retrieved_contexts,
                "response": response.text,
                "reference": item["reference"],
            }
        )

    evaluation_dataset = EvaluationDataset.from_list(evaluation_rows)
    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=model_name,
            api_key=api_key,
            temperature=0,
        )
    )
    result = evaluate(
        dataset=evaluation_dataset,
        metrics=[
            LLMContextRecall(llm=evaluator_llm),
            Faithfulness(llm=evaluator_llm),
            FactualCorrectness(llm=evaluator_llm),
        ],
        raise_exceptions=True,
    )
    print(result)


if __name__ == "__main__":
    main()
