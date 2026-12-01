# PhantomCite

A RAG question-answering app that checks its own citations. It answers questions from a
Wikipedia corpus with a locally served LLM, compresses the retrieved evidence to save tokens,
and uses an NLI model to flag **ghost citations**: claims whose cited passage no longer
supports them.

## Data
HotpotQA (Yang et al., 2018), distractor setting, from Hugging Face (`hotpotqa/hotpot_qa`).
Corpus = every Wikipedia paragraph in the dev set plus those from the first 20,000 training
questions (exact count is printed at ingest and saved to `data/corpus_stats.json`).
Evaluation questions = HotpotQA dev, which comes with gold supporting sentences.
Everything is downloaded automatically on first run.

## Run it (GPU machine with Docker + NVIDIA Container Toolkit)
```bash
git clone <repo> && cd phantomcite
docker compose up --build
```
First start downloads data, builds the indexes, and pulls the LLM (allow 20–40 minutes).
Later starts take about a minute. Open `http://<server-ip>:8501`.

## Run the experiment
```bash
docker compose exec app python eval.py --n 20      # smoke test
docker compose exec app python eval.py --n 300     # main result -> results/hybrid/
docker compose exec app python eval.py --retrieval-only --n 1000 --mode dense
docker compose exec app python eval.py --retrieval-only --n 1000 --mode bm25
```

## Run without Docker
```bash
pip install -r requirements.txt
ollama serve &  &&  ollama pull qwen2.5:3b
CORPUS_TRAIN_QUESTIONS=0 python -m src.ingest   # 0 = dev paragraphs only, quick
streamlit run app.py
```

## Layout
- `src/ingest.py`: download HotpotQA, build passages, BM25 and FAISS indexes
- `src/retriever.py`: hybrid BM25 + dense retrieval (reciprocal rank fusion)
- `src/compressor.py`: query-aware extractive compression to 100/75/50/25%
- `src/generator.py`: cited answer from the local LLM (Ollama), claim parsing
- `src/judge.py`: DeBERTa NLI support judge
- `src/pipeline.py`: ties it together; judges each claim against compressed and full passage
- `app.py`: Streamlit front end
- `eval.py`: metrics, confidence intervals, chart, judge-audit sample

## Models
- Answer model: Qwen2.5-3B-Instruct via Ollama (swap with `LLM_MODEL=llama3.2:3b`)
- Embeddings: BAAI/bge-small-en-v1.5
- NLI judge: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
