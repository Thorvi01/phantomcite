"""NLI judge: does the passage (premise) support the claim (hypothesis)?"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config


def _norm(label):
    label = label.lower()
    if label.startswith("entail"):
        return "entailment"
    if label.startswith("contra"):
        return "contradiction"
    return "neutral"


class NLIJudge:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
        self.model.to(self.device).eval()
        id2label = self.model.config.id2label
        self.labels = [_norm(id2label[i]) for i in range(len(id2label))]

    @torch.no_grad()
    def predict(self, pairs, batch_size=16):
        out = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            for row in self.model(**enc).logits.softmax(-1).cpu().tolist():
                probs = dict(zip(self.labels, row))
                out.append({"label": max(probs, key=probs.get), "probs": probs})
        return out
