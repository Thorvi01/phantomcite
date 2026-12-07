"""Run the experiment.
  Quick test:        python eval.py --n 20
  Main run:          python eval.py --n 300
  Retriever ablation (no LLM, fast):  python eval.py --retrieval-only --n 1000 --mode dense
Outputs go to results/<mode>/."""
import argparse
import random
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config
from src.data import read_jsonl
from src.generator import BRACKET

PUNCT = set(string.punctuation)


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def answer_found(gold, raw):
    """whole-word match with tags stripped, since substring let "no" match "not" and "2" match "[P2]"."""
    text = norm(BRACKET.sub(" ", raw))
    g = norm(gold)
    return bool(g) and re.search(rf"(?<!\S){re.escape(g)}(?!\S)", text) is not None


def boot_ci(num, den, n=1000, seed=0):
    """95% CI for sum(num)/sum(den), resampling questions."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    rates = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return np.percentile(rates, [2.5, 97.5])


def summarize(df):
    rows = []
    for r, g in df.groupby("ratio", sort=False):
        lo, hi = boot_ci(g.n_ghost, g.n_judged)
        miss, have = g[~g.evidence_complete], g[g.evidence_complete]
        rows.append({
            "evidence_kept_%": int(r * 100),
            "tokens_saved_%": 100 * (1 - g.words_kept.sum() / max(g.words_full.sum(), 1)),
            "ghost_rate_%": 100 * g.n_ghost.sum() / max(g.n_judged.sum(), 1),
            "ghost_rate_ci_low": 100 * lo, "ghost_rate_ci_high": 100 * hi,
            "ghosts_caused_by_compression_%": 100 * g.n_ghost_compression.sum() / max(g.n_ghost.sum(), 1),
            "answer_accuracy_%": 100 * g.correct.mean(),
            "gold_evidence_complete_%": 100 * g.evidence_complete.mean(),
            "abstain_when_evidence_missing_%": 100 * miss.abstained.mean() if len(miss) else np.nan,
            "abstain_when_evidence_present_%": 100 * have.abstained.mean() if len(have) else np.nan,
            "claims_with_invalid_citation": int(g.n_invalid.sum()),
            "retrieval_recall_%": 100 * g.gold_recall.mean(),
            "latency_mean_s": g.t_total.mean(), "latency_p95_s": g.t_total.quantile(0.95),
        })
    return pd.DataFrame(rows)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    x = summary["tokens_saved_%"]
    err = [summary["ghost_rate_%"] - summary["ghost_rate_ci_low"],
           summary["ghost_rate_ci_high"] - summary["ghost_rate_%"]]
    ax.errorbar(x, summary["ghost_rate_%"], yerr=err, marker="o", capsize=4, label="Ghost citation rate")
    ax.plot(x, summary["answer_accuracy_%"], marker="s", label="Answer accuracy")
    for xi, k in zip(x, summary["evidence_kept_%"]):
        ax.annotate(f"{k}% kept", (xi, 2), fontsize=8, ha="center")
    ax.set_xlabel("Tokens saved by compression (%)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out) / args.mode
    out.mkdir(parents=True, exist_ok=True)
    qs = read_jsonl(config.EVAL_QUESTIONS_PATH)
    random.Random(args.seed).shuffle(qs)
    qs = qs[:args.n]

    from src.pipeline import PhantomCite
    system = PhantomCite()

    if args.retrieval_only:
        recalls, both = [], []
        for q in tqdm(qs):
            passages, _ = system.retrieve(q["question"], mode=args.mode)
            titles = {p["title"] for p in passages}
            hits = sum(t in titles for t in q["gold"])
            recalls.append(hits / max(len(q["gold"]), 1))
            both.append(hits == len(q["gold"]))
        msg = (f"{args.mode}: mean gold-paragraph recall@{config.TOP_K} = {100 * np.mean(recalls):.1f}%, "
               f"both gold paragraphs retrieved = {100 * np.mean(both):.1f}% (n={len(qs)})")
        print(msg)
        (out / "retrieval_only.txt").write_text(msg + "\n")
        return

    rows, claims, skipped = [], [], []
    for q in tqdm(qs):
        passages, t_ret = system.retrieve(q["question"], mode=args.mode)  # same passages for every budget
        gold = {t: set(s) for t, s in q["gold"].items()}
        n_gold = sum(len(s) for s in gold.values())
        titles = {p["title"] for p in passages}
        recall = sum(t in titles for t in gold) / max(len(gold), 1)
        # run every budget first and only keep the question if they all work, so levels stay comparable
        results = {}
        for r in config.BUDGETS:
            try:
                results[r] = system.answer(q["question"], passages, r)
            except Exception as e:
                print(f"skip {q['id']} (failed at {r}): {e}")
                skipped.append(q["id"])
                break
        if len(results) < len(config.BUDGETS):
            continue
        for r, res in results.items():
            kept_gold = sum(len(gold[p["title"]] & set(p["kept"])) for p in res["passages"] if p["title"] in gold)
            cs = res["claims"]
            rows.append({
                "qid": q["id"], "type": q["type"], "level": q["level"], "ratio": r,
                "gold_recall": recall, "evidence_complete": n_gold > 0 and kept_gold == n_gold,
                "words_full": res["words_full"], "words_kept": res["words_kept"],
                "abstained": res["abstained"],
                "correct": (not res["abstained"]) and answer_found(q["answer"], res["raw"]),
                "n_claims": len(cs), "n_judged": sum(c["judged"] for c in cs),
                "n_ghost": sum(c["ghost"] for c in cs),
                "n_ghost_compression": sum(c.get("cause") == "compression" for c in cs),
                "n_ghost_model": sum(c.get("cause") == "model" for c in cs),
                "n_invalid": sum(bool(c["invalid_ids"]) for c in cs),
                "n_nocite": sum(c["status"] == "no_citation" for c in cs),
                "t_retrieve": t_ret, **{f"t_{k}": v for k, v in res["timings"].items()},
                "t_total": t_ret + sum(res["timings"].values()),
                "raw": res["raw"], "gold_answer": q["answer"],
            })
            for c in cs:
                claims.append({"qid": q["id"], "ratio": r, "question": q["question"], "claim": c["text"],
                               "premise": c.get("premise", ""), "status": c["status"],
                               "nli_full": c.get("nli_full", ""), "cause": c.get("cause", "")})

    df, cdf = pd.DataFrame(rows), pd.DataFrame(claims)
    df.to_csv(out / "per_question.csv", index=False)
    cdf.to_csv(out / "claims.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    plot(summary, out / "curve.png")
    judged = cdf[cdf.premise != ""]
    audit = judged.sample(min(100, len(judged)), random_state=args.seed).assign(human_label="")
    audit.to_csv(out / "judge_audit.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(1).to_string(index=False))
    if skipped:
        print(f"\n{len(skipped)} of {len(qs)} questions skipped (a budget failed): {', '.join(skipped[:10])}"
              + (" ..." if len(skipped) > 10 else ""))
        (out / "skipped.txt").write_text("\n".join(skipped) + "\n")
    print(f"\nSaved to {out}/  (fill in human_label in judge_audit.csv: supported / not_supported)")


if __name__ == "__main__":
    main()
