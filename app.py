import json

import streamlit as st

from src import config
from src.data import read_jsonl, wiki_url

st.set_page_config(page_title="PhantomCite", layout="wide")

STATUS = {
    "supported": ("green", "Supported by the cited passage"),
    "unsupported": ("red", "Ghost citation: the cited passage doesn't say this"),
    "contradicted": ("red", "Ghost citation: the cited passage contradicts this"),
    "invalid_citation": ("orange", "Cites a passage that wasn't provided"),
    "no_citation": ("gray", "No citation given"),
}


@st.cache_resource(show_spinner="Loading models and indexes...")
def load_system():
    from src.pipeline import PhantomCite
    return PhantomCite()


@st.cache_data
def examples():
    try:
        return [r["question"] for r in read_jsonl(config.EVAL_QUESTIONS_PATH)[:300]]
    except FileNotFoundError:
        return []


@st.cache_data
def corpus_size():
    try:
        return json.loads(config.STATS_PATH.read_text())["n_passages"]
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=512)
def run(question, ratio, mode):
    system = load_system()
    passages, t_ret = system.retrieve(question, mode=mode)
    res = system.answer(question, passages, ratio)
    res["timings"]["retrieve"] = t_ret
    return res


def esc(s):
    return s.replace("$", "\\$").replace("[", "\\[").replace("]", "\\]")


def cite_link(p, label):
    sent = p["sentences"][p["kept"][0]] if p["kept"] else next((s for s in p["sentences"] if s), None)
    return f"[{label}]({wiki_url(p['title'], sent)})"


def render(res):
    saved = 100 * (1 - res["words_kept"] / max(res["words_full"], 1))
    st.subheader(f"{int(res['ratio'] * 100)}% target, {100 - saved:.0f}% of evidence actually kept")
    a, b = st.columns(2)
    a.metric("Words saved", f"{saved:.0f}%")
    b.metric("Response time", f"{sum(res['timings'].values()):.1f} s")

    if res["abstained"]:
        st.info("The model said the passages don't contain the answer.")
    elif not res["claims"]:
        st.warning("The model's reply couldn't be split into claims. Raw reply below.")
    for c in res["claims"]:
        color, label = STATUS.get(c["status"], ("gray", c["status"]))
        links = " ".join(cite_link(res["passages"][i - 1], f"P{i}") for i in c["valid_ids"])
        st.markdown(f"{esc(c['text'])} {links}  \n:{color}-background[{label}]")
        if c.get("ghost"):
            st.caption("Why: compression deleted the supporting sentence." if c.get("cause") == "compression"
                       else "Why: even the full passage doesn't support this, so the model made it up.")

    with st.expander("Sources (crossed-out sentences were removed by compression)"):
        for i, p in enumerate(res["passages"], 1):
            st.markdown(f"**P{i}: [{esc(p['title'])}]({wiki_url(p['title'])})**")
            parts = [esc(s) if si in p["kept"] else f":gray[~~{esc(s)}~~]"
                     for si, s in enumerate(p["sentences"]) if s]
            st.markdown(" ".join(parts) or "_empty_")
    with st.expander("Timing and raw model reply"):
        st.json({k: round(v, 3) for k, v in res["timings"].items()})
        st.code(res["raw"])


st.title("PhantomCite")
st.write("Ask a question. Shrink the evidence. See whether each citation still holds up.")

with st.sidebar:
    pct = st.select_slider("Evidence kept after compression", options=[100, 75, 50, 25], value=100,
                           format_func=lambda v: f"{v}%")
    mode = st.radio("Retriever", ["hybrid", "dense", "bm25"], horizontal=True)
    compare = st.toggle("Compare all four levels side by side")
    st.divider()
    n = corpus_size()
    st.caption(f"Answer model: {config.LLM_MODEL}, running locally")
    st.caption(f"Citation judge: {config.NLI_MODEL.split('/')[-1]}")
    if n:
        st.caption(f"Corpus: {n:,} Wikipedia paragraphs (HotpotQA)")

example = st.selectbox("Pick an example question, or type your own below", [""] + examples())
with st.form("ask"):
    q = st.text_input("Question", value=example)
    if st.form_submit_button("Ask", type="primary") and q.strip():
        st.session_state["q"] = q.strip()

question = st.session_state.get("q")
if question:
    ratios = config.BUDGETS if compare else [pct / 100]
    for col, r in zip(st.columns(len(ratios)), ratios):
        with col:
            try:
                with st.spinner("Retrieving, answering, checking citations..."):
                    res = run(question, r, mode)
                render(res)
            except Exception as e:
                st.error(f"This request failed: {e}. Check that Ollama is running and the model is pulled.")
