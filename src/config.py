"""All settings in one place. Override any of them with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
PASSAGES_PATH = DATA_DIR / "passages.jsonl"
EVAL_QUESTIONS_PATH = DATA_DIR / "eval_questions.jsonl"
FAISS_PATH = DATA_DIR / "dense.faiss"
BM25_DIR = DATA_DIR / "bm25"
STATS_PATH = DATA_DIR / "corpus_stats.json"

# Corpus = every paragraph in the HotpotQA dev set + the first N training questions' paragraphs.
CORPUS_TRAIN_QUESTIONS = int(os.getenv("CORPUS_TRAIN_QUESTIONS", "20000"))

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NLI_MODEL = os.getenv("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

TOP_K = int(os.getenv("TOP_K", "5"))
BUDGETS = [1.0, 0.75, 0.5, 0.25]  # fraction of each passage's words kept
