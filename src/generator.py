"""Ask the local LLM (served by Ollama) for a cited answer, then split it into claims."""
import re

import requests

from . import config

SYSTEM = """You answer questions using ONLY the numbered passages you are given.
Rules:
1. Write 1 to 3 short, complete sentences. Each sentence must make sense on its own, so restate the subject of the question.
2. End every sentence with the tag of the passage that supports it, like [P2], or [P1][P3] if it needs two.
3. Use only facts stated in the passages. Do not use your own knowledge. Many questions need you to combine facts from two passages; do that.
4. Only if the passages do not contain the facts needed, reply with exactly: INSUFFICIENT EVIDENCE

Example:
Passages:
[P1] Ann Lee: Ann Lee is a Canadian painter.
[P2] Bo Chan: Bo Chan (born 1970) is a Canadian sculptor.
Question: Are Ann Lee and Bo Chan the same nationality?
Answer: Yes, Ann Lee and Bo Chan are both Canadian. Ann Lee is a Canadian painter [P1]. Bo Chan is a Canadian sculptor [P2]."""

ABSTAIN = "INSUFFICIENT EVIDENCE"
BRACKET = re.compile(r"\[([Pp]?\s*\d+(?:\s*[,;]\s*[Pp]?\s*\d+)*)\]")
# a claim ends at its tags once a new sentence starts (splitting on . or ! broke stuff like "Hey Pa!")
CLAIM_END = re.compile(r"((?:\s*" + BRACKET.pattern + r")+\s*[.!?]?)\s+(?=[A-Z0-9\"'(“])")


def build_prompt(question, cpassages):
    blocks = [f"[P{i}] {p['title']}: {p['text'] or '(nothing left after compression)'}"
              for i, p in enumerate(cpassages, 1)]
    return "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def generate(question, cpassages):
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", timeout=180, json={
        "model": config.LLM_MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(question, cpassages)}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 200},
    })
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def parse_answer(raw, n_passages):
    if ABSTAIN in raw.upper():
        return {"abstained": True, "claims": []}
    raw = raw.strip()
    parts, start = [], 0
    for m in CLAIM_END.finditer(raw):
        parts.append(raw[start:m.end(1)])
        start = m.end()
    parts.append(raw[start:])  # whatever's left after the last tags
    chunks = []
    for part in parts:
        if not part.strip():
            continue
        if chunks and not BRACKET.sub("", part).strip(" .,;!?"):
            chunks[-1] += " " + part  # tags sitting on their own go with the claim before them
        else:
            chunks.append(part)
    claims = []
    for c in chunks:
        ids = [int(x) for g in BRACKET.findall(c) for x in re.findall(r"\d+", g)]
        ids = list(dict.fromkeys(ids))
        text = re.sub(r"\s+([.,;!?])", r"\1", " ".join(BRACKET.sub(" ", c).split())).strip()
        if not text:
            continue
        claims.append({"text": text,
                       "valid_ids": [i for i in ids if 1 <= i <= n_passages],
                       "invalid_ids": [i for i in ids if not 1 <= i <= n_passages]})
    return {"abstained": False, "claims": claims}
