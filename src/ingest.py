"""Build the corpus and search indexes from HotpotQA.  Run:  python -m src.ingest"""
import collections
import json

import numpy as np

from . import config
from .data import load_hotpot, write_jsonl


def collect():
    passages = {}  # title -> list of sentences (HotpotQA paragraphs are keyed by article title)

    def add(ex):
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title not in passages:
                passages[title] = [s.strip() for s in sents]  # keep indices aligned with gold sent_ids

    eval_rows = []
    for ex in load_hotpot("validation"):
        add(ex)
        gold = collections.defaultdict(list)
        for t, sid in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]):
            gold[t].append(int(sid))
        eval_rows.append({"id": ex["id"], "question": ex["question"], "answer": ex["answer"],
                          "type": ex["type"], "level": ex["level"], "gold": dict(gold)})

    if config.CORPUS_TRAIN_QUESTIONS > 0:
        for ex in load_hotpot(f"train[:{config.CORPUS_TRAIN_QUESTIONS}]"):
            add(ex)

    rows = [{"pid": i, "title": t, "sentences": s} for i, (t, s) in enumerate(passages.items())]
    return rows, eval_rows


def stats(rows, eval_rows):
    words = np.array([sum(len(s.split()) for s in r["sentences"]) for r in rows])
    sents = np.array([sum(1 for s in r["sentences"] if s) for r in rows])
    return {
        "n_passages": len(rows),
        "n_sentences": int(sents.sum()),
        "words_per_passage": {"mean": float(words.mean()), "median": float(np.median(words)),
                              "p95": float(np.percentile(words, 95))},
        "sentences_per_passage": {"mean": float(sents.mean()), "median": float(np.median(sents))},
        "n_eval_questions": len(eval_rows),
        "eval_question_types": dict(collections.Counter(r["type"] for r in eval_rows)),
        "eval_question_levels": dict(collections.Counter(r["level"] for r in eval_rows)),
    }


def main():
    import torch  # must load before faiss crashed on macOS the reverse order segfaults (clashing OpenMP)
    import bm25s
    import faiss
    from sentence_transformers import SentenceTransformer

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading HotpotQA and collecting passages...")
    rows, eval_rows = collect()
    write_jsonl(config.EVAL_QUESTIONS_PATH, eval_rows)
    s = stats(rows, eval_rows)
    config.STATS_PATH.write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))

    texts = [r["title"] + ". " + " ".join(x for x in r["sentences"] if x) for r in rows]

    print("Building BM25 index...")
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize(texts, stopwords="en"))
    bm.save(str(config.BM25_DIR))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding {len(texts):,} passages on {device}...")
    model = SentenceTransformer(config.EMBED_MODEL, device=device)
    emb = model.encode(texts, batch_size=256, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(config.FAISS_PATH))

    write_jsonl(config.PASSAGES_PATH, rows)  # written last: its presence means ingest finished
    print("Done.")


if __name__ == "__main__":
    main()
