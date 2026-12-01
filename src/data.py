import json
from urllib.parse import quote


def load_hotpot(split):
    from datasets import load_dataset
    try:
        return load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    except Exception:
        return load_dataset("hotpot_qa", "distractor", split=split, trust_remote_code=True)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def wiki_url(title, sentence=None):
    """Link to the Wikipedia article. If a sentence is given, add a text fragment so the
    browser scrolls to and highlights that passage (works in Chrome/Edge/Safari)."""
    url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
    if sentence:
        snippet = " ".join(sentence.split()[:8])
        url += "#:~:text=" + quote(snippet, safe="").replace("-", "%2D")
    return url
