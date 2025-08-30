#!/usr/bin/env python3
"""
ask.py
Retrieval over PDF chunks with:
- Dense retrieval (FAISS or scikit-learn)
- BM25 sparse retrieval
- Hybrid (BM25 + dense) with weighted fusion
- FAISS persist/load
- Optional cross-encoder reranker
- MMR-based extractive answers
- Thresholds, candidate fan-out, timings

Examples:
  python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl --top_k 5 --answer
  python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl --top_k 5 --retriever hybrid --alpha 0.6 --answer
  python ask.py --index artifacts/index.npz --meta artifacts/meta.jsonl --top_k 5 --engine faiss --faiss_path artifacts/faiss.index --persist_faiss
"""

import argparse, json, os, re, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer

# Engines for dense
_ENGINE_CHOICES = ("auto", "faiss", "sklearn")
_HAS_FAISS = False
try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:
    pass

from sklearn.neighbors import NearestNeighbors

# Reranker (optional)
try:
    from sentence_transformers import CrossEncoder
    _HAS_RERANKER = True
except Exception:
    _HAS_RERANKER = False

# BM25
from rank_bm25 import BM25Okapi


def load_meta(path):
    return [json.loads(l) for l in open(path, "r", encoding="utf-8")]


# ---------- BM25 helpers ----------
_TOKEN_RE = re.compile(r"[a-z0-9]+")

def tokenize(text: str):
    return _TOKEN_RE.findall(text.lower())

def build_bm25(metas):
    corpus = [tokenize(m["text"]) for m in metas]
    return BM25Okapi(corpus), corpus


# ---------- FAISS helpers ----------
def build_faiss(embs: np.ndarray):
    import faiss
    index = faiss.IndexFlatIP(embs.shape[1])  # inner product on normalized vectors ≈ cosine sim
    index.add(embs.astype("float32"))
    return index

def save_faiss(index, path: str):
    import faiss
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)

def load_faiss(path: str):
    import faiss
    return faiss.read_index(path)


# ---------- Utility ----------
def minmax_norm(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0: return a
    mn, mx = float(a.min()), float(a.max())
    if mx - mn < 1e-12:
        return np.zeros_like(a)
    return (a - mn) / (mx - mn)


def extractive_answer_mmr(query: str, passages, model: SentenceTransformer, max_sentences: int = 5, lambda_div: float = 0.7) -> str:
    # naive sentence split
    sents = []
    for p in passages:
        for s in p.split(". "):
            s = s.strip()
            if len(s) >= 20:
                sents.append(s)
    if not sents:
        return "(no sentences found in retrieved passages)"

    qv = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    sv = model.encode(sents, convert_to_numpy=True, normalize_embeddings=True)

    rel = (sv @ qv.T).ravel()   # relevance to query
    selected, selected_vecs, available = [], [], set(range(len(sents)))

    while len(selected) < min(max_sentences, len(sents)):
        if not selected:
            i = int(np.argmax(rel))
            selected.append(i); selected_vecs.append(sv[i]); available.remove(i); continue
        sel = np.stack(selected_vecs, axis=0)
        sims_to_sel = sv[list(available)] @ sel.T
        max_sim = sims_to_sel.max(axis=1)
        cand_idx = np.array(list(available))
        mmr = 0.7 * rel[cand_idx] - 0.3 * max_sim
        j = int(cand_idx[np.argmax(mmr)])
        selected.append(j); selected_vecs.append(sv[j]); available.remove(j)

    out, seen = [], set()
    for i in selected:
        if sents[i] not in seen:
            out.append("• " + sents[i].rstrip(".") + ".")
            seen.add(sents[i])
    return "\n".join(out) if out else "(no good sentences)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="npz file with 'embeddings'")
    ap.add_argument("--meta", required=True, help="jsonl metadata file")
    ap.add_argument("--top_k", type=int, default=5, help="results to show")
    ap.add_argument("--k_candidates", type=int, default=30, help="retrieve this many first (per retriever)")
    ap.add_argument("--min_sim", type=float, default=0.20, help="dense sim threshold (for dense/hybrid)")
    ap.add_argument("--engine", choices=_ENGINE_CHOICES, default="auto", help="dense search backend")
    ap.add_argument("--faiss_path", default="artifacts/faiss.index", help="FAISS index path")
    ap.add_argument("--persist_faiss", action="store_true", help="save FAISS to --faiss_path after building")
    ap.add_argument("--retriever", choices=("dense","bm25","hybrid"), default="dense", help="retrieval strategy")
    ap.add_argument("--alpha", type=float, default=0.6, help="hybrid weighting: alpha*dense + (1-alpha)*bm25")
    ap.add_argument("--use_reranker", action="store_true", help="rerank candidates with cross-encoder")
    ap.add_argument("--answer", action="store_true", help="print MMR extractive answer from top passages")
    ap.add_argument("--max_sentences", type=int, default=5, help="lines in extractive answer")
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="embedding model (same used for indexing)")
    args = ap.parse_args()

    # load embeddings + meta
    model = SentenceTransformer(args.model)
    embs = np.load(args.index)["embeddings"]  # normalized (N, d)
    metas = load_meta(args.meta)
    N = embs.shape[0]
    if N == 0:
        print("No embeddings found in index."); return

    # BM25 (always build; cheap)
    bm25, bm25_corpus = build_bm25(metas)

    # Dense engine
    engine = args.engine if args.engine != "auto" else ("faiss" if _HAS_FAISS else "sklearn")
    if engine == "faiss":
        if not _HAS_FAISS:
            print("FAISS not installed; falling back to sklearn."); engine = "sklearn"
        elif os.path.exists(args.faiss_path):
            print(f"Loading FAISS index from {args.faiss_path} …")
            faiss_index = load_faiss(args.faiss_path)
        else:
            print("Building FAISS index in memory …")
            faiss_index = build_faiss(embs)
            if args.persist_faiss:
                save_faiss(faiss_index, args.faiss_path)
                print(f"Saved FAISS index -> {args.faiss_path}")
    if engine == "sklearn":
        nn = NearestNeighbors(n_neighbors=min(max(args.k_candidates, args.top_k), N), metric="cosine").fit(embs)

    # optional reranker
    reranker = None
    if args.use_reranker:
        if not _HAS_RERANKER:
            print("CrossEncoder not available; install sentence-transformers. Proceeding without reranker.")
        else:
            print("Loading reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    print(f"Retriever: {args.retriever} | Dense engine: {engine}")
    print("Type a question (Ctrl+C to exit):")
    for line in sys.stdin:
        q = line.strip()
        if not q:
            print("(empty) ask again:"); continue

        # ----- DENSE -----
        t0 = time.time()
        q_emb = model.encode([q], convert_to_numpy=True, normalize_embeddings=True)  # (1, d)
        t_embed = (time.time() - t0) * 1000

        kd = min(max(args.k_candidates, args.top_k), N)
        t1 = time.time()
        if engine == "faiss":
            sims_d, ids_d = faiss_index.search(q_emb.astype("float32"), kd)
            sims_d, ids_d = sims_d[0], ids_d[0]   # sims already cosine sim (because normalized)
        else:
            dist, idx = nn.kneighbors(q_emb, n_neighbors=kd, return_distance=True)
            sims_d, ids_d = (1.0 - dist[0]), idx[0]
        t_dense = (time.time() - t1) * 1000

        # ----- BM25 -----
        t2 = time.time()
        q_tok = tokenize(q)
        bm25_scores = bm25.get_scores(q_tok)      # length N
        # top-k BM25 indices:
        ids_b = np.argsort(-bm25_scores)[:kd]
        scores_b = bm25_scores[ids_b]
        t_bm25 = (time.time() - t2) * 1000

        # ----- CANDIDATES (per retriever) -----
        cand = []
        if args.retriever == "dense":
            # apply dense threshold
            for s, i in zip(sims_d, ids_d):
                if float(s) >= args.min_sim:
                    cand.append((float(s), int(i)))
        elif args.retriever == "bm25":
            cand = list(zip([float(s) for s in scores_b], [int(i) for i in ids_b]))
        else:  # hybrid
            # union candidates from both
            cand_ids = set(int(i) for i in ids_d) | set(int(i) for i in ids_b)
            cand_ids = list(cand_ids)

            # dense sim for any id (use dot since embs + q_emb are normalized)
            d_scores = np.array([float(np.dot(embs[i], q_emb[0])) for i in cand_ids])
            b_scores = np.array([float(bm25_scores[i]) for i in cand_ids])

            d_norm = minmax_norm(d_scores)
            b_norm = minmax_norm(b_scores)

            fused = args.alpha * d_norm + (1.0 - args.alpha) * b_norm

            # apply dense threshold to keep quality (optional)
            mask = d_scores >= args.min_sim
            cand = [(float(f), int(i)) for f, i, keep in zip(fused, cand_ids, mask) if keep]

        # sort and cap
        cand.sort(reverse=True)
        cand = cand[:args.top_k]

        # optional reranker
        if reranker and cand:
            top_ids = [i for _, i in cand]
            pairs = [(q, metas[i]["text"]) for i in top_ids]
            scores = reranker.predict(pairs)  # higher = better
            cand = list(zip([float(s) for s in scores], top_ids))
            cand.sort(reverse=True)
            cand = cand[:args.top_k]

        # output
        if not cand:
            print("\nNo strong matches (below threshold or empty). Try a more specific question or lower --min_sim.\n")
            continue

        print(f"\nTop contexts (embed ~{t_embed:.1f} ms | dense ~{t_dense:.1f} ms | bm25 ~{t_bm25:.1f} ms) [{engine}]:")
        top_passages = []
        for rank, (score, i) in enumerate(cand, start=1):
            m = metas[i]; top_passages.append(m["text"])
            p_start, p_end = m.get("page_start","?"), m.get("page_end","?")
            print(f"[{rank}] score≈{score:.3f} | {m['pdf']}#chunk{m['chunk_id']} (p{p_start}-{p_end})")
            snippet = m["text"]
            print("   ", (snippet[:180] + "...") if len(snippet) > 180 else snippet)

        if args.answer:
            print("\nAnswer (extractive):")
            print(extractive_answer_mmr(q, top_passages, model, max_sentences=args.max_sentences))

        print("\nNext question:")


if __name__ == "__main__":
    main()
