"""Runs at container start: build indexes if missing, fetch the judge model, pull the LLM."""
import time

import requests

from . import config


def indexes_ready():
    return all(p.exists() for p in (config.PASSAGES_PATH, config.EVAL_QUESTIONS_PATH,
                                    config.FAISS_PATH, config.BM25_DIR))


def wait_for_ollama(timeout=300):
    start = time.time()
    while time.time() - start < timeout:
        try:
            requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5).raise_for_status()
            return
        except requests.RequestException:
            time.sleep(3)
    raise RuntimeError(f"Ollama not reachable at {config.OLLAMA_URL}")


def main():
    if not indexes_ready():
        from . import ingest
        ingest.main()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    AutoTokenizer.from_pretrained(config.NLI_MODEL)
    AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)

    wait_for_ollama()
    print(f"Pulling {config.LLM_MODEL} (first run only takes a while)...")
    requests.post(f"{config.OLLAMA_URL}/api/pull", timeout=3600,
                  json={"model": config.LLM_MODEL, "name": config.LLM_MODEL, "stream": False}
                  ).raise_for_status()
    print("Ready.")


if __name__ == "__main__":
    main()
