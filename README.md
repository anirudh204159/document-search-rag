RAG over PDFs — BM25 + Dense Hybrid (Local)

What: Local Retrieval-Augmented “search” over PDFs.
Why: Ask natural questions; get evidence-backed snippets + a concise extractive answer.
How: Sentence & page-aware chunking → BM25 + dense (FAISS/sklearn) → optional cross-encoder rerank → MMR extractive answer.
Extras: Eval harness (Recall@k, MRR), FAISS persist/load, thresholds, timings.

Features

🧩 Sentence + page-aware chunking (provenance you can trust)

🔎 Hybrid retrieval: BM25 + dense embeddings with weighted fusion

⚡ FAISS ANN (persist/load) or sklearn fallback

🎯 Optional cross-encoder reranker for quality

📝 MMR extractive answers (concise & non-redundant)

📏 Eval: Recall@k / MRR; timing & similarity thresholds

Quickstart - 

python -m venv .venv
# win:
.venv\Scripts\activate
# mac/linux:
source .venv/bin/activate

pip install -r requirements.txt
# put text-based PDFs in ./data

python build_index.py --pdf_dir data --out artifacts/index.npz --meta artifacts/meta.jsonl

# dense only
python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl --top_k 5 --answer

# hybrid (BM25 + dense)
python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl \
--retriever hybrid --alpha 0.6 --top_k 5 --k_candidates 30 --min_sim 0.20 --answer

# persist/load FAISS
python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl \
--engine faiss --faiss_path artifacts/faiss.index --persist_faiss --top_k 5 --answer
