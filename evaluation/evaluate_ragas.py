"""
RAGAS evaluation of the NBA RAG assistant.

Pipeline:
    1. Load the test set (evaluation/test_questions.json).
    2. For each question, run the SAME RAG chain as the Streamlit prototype
       (FAISS retrieval + identical prompt + same Mistral model) and store
       the answer and the retrieved contexts.
    3. Score every answer with RAGAS, using a stronger LLM as judge.
    4. Save per-question scores and per-category averages as CSV files.

Usage (from the project root, with the virtual environment activated):
    python evaluation/evaluate_ragas.py --tag before            # full run
    python evaluation/evaluate_ragas.py --tag before --limit 2  # quick test on 2 questions
    python evaluation/evaluate_ragas.py --tag before --per-category 2  # 2 questions per category
    python evaluation/evaluate_ragas.py --tag before --skip-generation
        # re-score answers already saved, without calling the assistant again
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Make the project root importable (utils/...)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mistralai.client import MistralClient  # noqa: E402
from mistralai.models.chat_completion import ChatMessage  # noqa: E402

from utils.config import MISTRAL_API_KEY, MODEL_NAME, SEARCH_K, EMBEDDING_MODEL  # noqa: E402
from utils.vector_store import VectorStoreManager  # noqa: E402
from utils.tracing import setup_logfire  # noqa: E402

import logfire  # noqa: E402

setup_logfire()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "test_questions.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# Judge model: must be at least as strong as the evaluated model (ministral-8b).
# mistral-small / medium are rate-limited on the free tier, mistral-large is not available.
JUDGE_MODEL = "ministral-14b-2512"

# Mistral free tier ("Experiment"): 2 requests per minute per model.
# With a paid tier ("Scale"), set SLEEP_BETWEEN_CALLS = 1 and JUDGE_REQUESTS_PER_SECOND = 1.
SLEEP_BETWEEN_CALLS = 31.0  # seconds between two questions (1 chat call each)
JUDGE_REQUESTS_PER_SECOND = 2 / 60  # RAGAS sends many judge calls per question
MAX_RETRIES = 5

# Prompt copied verbatim from MistralChat.py so that we evaluate the prototype as is.
SYSTEM_PROMPT = """Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA.
Ta mission est de répondre aux questions des fans en animant le débat.

---
{context_str}
---

QUESTION DU FAN:
{question}

RÉPONSE DE L'ANALYSTE NBA:"""

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluate_ragas")


# ---------------------------------------------------------------------------
# Step 1-2: run the prototype RAG chain on every question
# ---------------------------------------------------------------------------
def call_with_retry(fn, *args, **kwargs):
    """Call the Mistral API, waiting longer after each 429 (rate limit) error."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # mistralai 0.4.2 raises generic API exceptions
            if "429" in str(e) and attempt < MAX_RETRIES:
                wait = 10 * attempt
                logger.warning(f"Rate limited, retry {attempt}/{MAX_RETRIES} in {wait}s")
                time.sleep(wait)
            else:
                raise


@logfire.instrument("rag: {question}")
def run_rag(question: str, vsm: VectorStoreManager, client: MistralClient) -> dict:
    """Reproduce the prototype logic: retrieve SEARCH_K chunks, build the prompt, ask the LLM."""
    with logfire.span("faiss search", k=SEARCH_K) as span:
        results = call_with_retry(vsm.search, question, k=SEARCH_K)
        span.set_attribute("sources", [r["metadata"].get("source", "") for r in results])
    contexts = [r["text"] for r in results]

    if results:
        context_str = "\n\n---\n\n".join(
            f"Source: {r['metadata'].get('source', 'Inconnue')} (Score: {r['score']:.1f}%)\nContenu: {r['text']}"
            for r in results
        )
    else:
        context_str = "Aucune information pertinente trouvée dans la base de connaissances pour cette question."

    prompt = SYSTEM_PROMPT.format(context_str=context_str, question=question)
    with logfire.span("mistral chat", model=MODEL_NAME) as span:
        response = call_with_retry(
            client.chat,
            model=MODEL_NAME,
            messages=[ChatMessage(role="user", content=prompt)],
            temperature=0.1,  # same value as the prototype
        )
        span.set_attribute("answer", response.choices[0].message.content)
    return {
        "answer": response.choices[0].message.content,
        "contexts": contexts,
        "sources": [r["metadata"].get("source", "") for r in results],
    }


def generate_answers(questions: list[dict], answers_file: Path) -> list[dict]:
    vsm = VectorStoreManager()
    if vsm.index is None:
        sys.exit("FAISS index not found: run `python indexer.py` first.")
    client = MistralClient(api_key=MISTRAL_API_KEY)

    records = []
    for i, q in enumerate(questions, start=1):
        logger.info(f"[{i}/{len(questions)}] {q['id']} - {q['question']}")
        out = run_rag(q["question"], vsm, client)
        records.append({**q, **out})
        time.sleep(SLEEP_BETWEEN_CALLS)

    answers_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Answers saved to {answers_file}")
    return records


# ---------------------------------------------------------------------------
# Step 3: RAGAS scoring
# ---------------------------------------------------------------------------
def score_with_ragas(records: list[dict]) -> pd.DataFrame:
    # Imported here so that `--help` and generation work even if RAGAS is slow to import
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    from langchain_core.rate_limiters import InMemoryRateLimiter

    # Free tier: 2 requests per minute for the judge model -> 2/60 requests per second
    rate_limiter = InMemoryRateLimiter(requests_per_second=JUDGE_REQUESTS_PER_SECOND, check_every_n_seconds=0.1)
    judge = LangchainLLMWrapper(
        ChatMistralAI(
            model=JUDGE_MODEL,
            api_key=MISTRAL_API_KEY,
            temperature=0,
            max_retries=MAX_RETRIES,
            rate_limiter=rate_limiter,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(MistralAIEmbeddings(model=EMBEDDING_MODEL, api_key=MISTRAL_API_KEY))

    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r["ground_truth"],
        }
        for r in records
    ])

    metrics = [
        Faithfulness(),                       # is the answer supported by the retrieved contexts?
        # Does the answer address the question?
        # strictness=1: with the default (3), langchain-mistralai crashes when merging the
        # token counts of several completions (TypeError: dict += dict) and RAGAS returns NaN.
        ResponseRelevancy(strictness=1),
        LLMContextPrecisionWithReference(),   # are the retrieved chunks relevant?
        LLMContextRecall(),                   # do the chunks contain what is needed for the reference answer?
        FactualCorrectness(),                 # does the answer match the expected answer (ground truth)?
    ]

    # One worker at a time + long timeout: slower but avoids free-tier rate limits
    run_config = RunConfig(max_workers=1, timeout=180, max_retries=MAX_RETRIES, max_wait=60)

    result = evaluate(dataset=dataset, metrics=metrics, llm=judge, embeddings=embeddings, run_config=run_config)
    scores = result.to_pandas()

    # Put id / category back next to the scores
    meta = pd.DataFrame([{"id": r["id"], "category": r["category"]} for r in records])
    return pd.concat([meta, scores], axis=1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RAGAS evaluation of the NBA RAG assistant")
    parser.add_argument("--tag", default="before", help="Run name, e.g. 'before' or 'after'")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N questions")
    parser.add_argument(
        "--per-category", type=int, default=None,
        help="Only evaluate the first N questions of each category (same subset at every run)",
    )
    parser.add_argument("--skip-generation", action="store_true", help="Re-use saved answers")
    args = parser.parse_args()

    if not MISTRAL_API_KEY:
        sys.exit("MISTRAL_API_KEY is missing from .env")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    answers_file = RESULTS_DIR / f"answers_{args.tag}.json"

    if args.skip_generation:
        records = json.loads(answers_file.read_text(encoding="utf-8"))
    else:
        questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
        if args.per_category:
            # Deterministic subset: the first N questions of each category, in file order
            questions = (
                pd.DataFrame(questions).groupby("category", sort=False).head(args.per_category).to_dict("records")
            )
        questions = questions[: args.limit]
        logger.info(f"{len(questions)} questions selected")
        records = generate_answers(questions, answers_file)

    scores = score_with_ragas(records)
    scores_file = RESULTS_DIR / f"ragas_scores_{args.tag}.csv"
    scores.to_csv(scores_file, index=False)

    metric_cols = [c for c in scores.columns if scores[c].dtype.kind == "f"]
    summary = scores.groupby("category")[metric_cols].mean().round(3)
    summary.loc["OVERALL"] = scores[metric_cols].mean().round(3)
    summary_file = RESULTS_DIR / f"ragas_summary_{args.tag}.csv"
    summary.to_csv(summary_file)

    print("\n=== RAGAS scores by category ===")
    print(summary.to_string())
    print(f"\nModel evaluated: {MODEL_NAME} | Judge: {JUDGE_MODEL} | k={SEARCH_K}")
    print(f"Details: {scores_file}\nSummary: {summary_file}")


if __name__ == "__main__":
    main()
