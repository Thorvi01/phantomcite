"""retrieve -> compress -> answer -> judge. Each claim is judged twice: against the
compressed passage it cites and against the full passage. That pair tells us WHY a
citation failed: compression removed the evidence, or the model made it up."""
import time

import torch
from sentence_transformers import SentenceTransformer

from . import config
from .compressor import compress
from .generator import generate, parse_answer
from .judge import NLIJudge
from .retriever import HybridRetriever


class PhantomCite:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(config.EMBED_MODEL, device=device)
        self.retriever = HybridRetriever(self.embedder)
        self.judge = NLIJudge(device)

    def retrieve(self, question, k=config.TOP_K, mode="hybrid"):
        t0 = time.perf_counter()
        passages = self.retriever.search(question, k=k, mode=mode)
        return passages, time.perf_counter() - t0

    def answer(self, question, passages, ratio):
        t = {}
        t0 = time.perf_counter()
        cps = compress(question, passages, ratio, self.embedder)
        t["compress"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        raw = generate(question, cps)
        t["llm"] = time.perf_counter() - t0

        parsed = parse_answer(raw, len(cps))
        t0 = time.perf_counter()
        self._judge(parsed["claims"], cps)
        t["judge"] = time.perf_counter() - t0

        return {"question": question, "ratio": ratio, "raw": raw, "abstained": parsed["abstained"],
                "claims": parsed["claims"], "passages": cps, "timings": t,
                "words_full": sum(p["words_full"] for p in cps),
                "words_kept": sum(p["words_kept"] for p in cps)}

    def _judge(self, claims, cps):
        pairs, slots = [], []
        for c in claims:
            c.update(judged=False, ghost=False)
            if not c["valid_ids"]:
                c["status"] = "invalid_citation" if c["invalid_ids"] else "no_citation"
                continue
            cited = [cps[i - 1] for i in c["valid_ids"]]
            c["premise"] = " ".join(f"{p['title']}: {p['text']}" for p in cited if p["text"])
            full = " ".join(f"{p['title']}: {' '.join(s for s in p['sentences'] if s)}" for p in cited)
            c["judged"] = True
            if c["premise"]:
                slots.append((c, "nli_compressed"))
                pairs.append((c["premise"], c["text"]))
            else:
                c["nli_compressed"] = "neutral"  # every cited sentence was deleted
            slots.append((c, "nli_full"))
            pairs.append((full, c["text"]))

        for (c, key), verdict in zip(slots, self.judge.predict(pairs)):
            c[key] = verdict["label"]

        for c in claims:
            if not c["judged"]:
                continue
            c["status"] = {"entailment": "supported",
                           "contradiction": "contradicted"}.get(c["nli_compressed"], "unsupported")
            c["ghost"] = c["status"] != "supported"
            if c["ghost"]:
                c["cause"] = "compression" if c["nli_full"] == "entailment" else "model"
