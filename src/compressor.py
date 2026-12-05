"""Extractive compression: inside each passage, keep the sentences most similar to the
question until the word budget (ratio x passage length) is used up. Sentences are kept
whole, so the last one may overshoot the budget when that lands closer to it than
stopping short would; the words actually kept are reported, not just the target ratio.
Every passage keeps its ID, so the model can still cite it even if its key sentence is gone."""
from . import config


def _words(s):
    return len(s.split())


def _pack(p, kept):
    live = [i for i, s in enumerate(p["sentences"]) if s]
    kept = sorted(kept)
    text = " ".join(p["sentences"][i] for i in kept)
    return {**p, "kept": kept, "removed": [i for i in live if i not in kept], "text": text,
            "words_full": sum(_words(p["sentences"][i]) for i in live), "words_kept": _words(text)}


def compress(question, passages, ratio, embedder):
    if ratio >= 1.0:
        return [_pack(p, [i for i, s in enumerate(p["sentences"]) if s]) for p in passages]

    flat = [(pi, si) for pi, p in enumerate(passages) for si, s in enumerate(p["sentences"]) if s]
    if not flat:
        return [_pack(p, []) for p in passages]
    sv = embedder.encode([passages[pi]["sentences"][si] for pi, si in flat],
                         normalize_embeddings=True, convert_to_numpy=True)
    qv = embedder.encode([config.QUERY_PREFIX + question], normalize_embeddings=True,
                         convert_to_numpy=True)[0]
    score = {key: float(x) for key, x in zip(flat, sv @ qv)}

    out = []
    for pi, p in enumerate(passages):
        live = [si for si, s in enumerate(p["sentences"]) if s]
        budget = ratio * sum(_words(p["sentences"][si]) for si in live)
        kept, used = [], 0
        for si in sorted(live, key=lambda si: score[(pi, si)], reverse=True):
            w = _words(p["sentences"][si])
            if used + w <= budget:
                kept.append(si)
                used += w
            elif used + w - budget < budget - used:
                # Overshooting by a little is closer to the target than stopping short by a lot.
                # Without this, a passage whose sentences are all longer than the budget
                # (e.g. a one-sentence paragraph at 75%) would lose everything.
                kept.append(si)
                used += w
                break
        out.append(_pack(p, kept))
    return out
