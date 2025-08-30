# eval_rag.py
# Minimal eval: Recall@k and MRR on a small query set.
# queries.jsonl lines: {"q": "...", "must_contain": ["word1","word2"]}

import json, argparse, numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

def load_meta(meta_path):
    return [json.loads(l) for l in open(meta_path, "r", encoding="utf-8")]

def load_queries(path):
    return [json.loads(l) for l in open(path, "r", encoding="utf-8")]

def hit(text, must_contain):
    t = text.lower()
    return all(w.lower() in t for w in must_contain)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--queries", required=True)  # queries.jsonl
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    embs = np.load(args.index)["embeddings"]
    metas = load_meta(args.meta)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    nn = NearestNeighbors(n_neighbors=args.k, metric="cosine").fit(embs)

    Q = load_queries(args.queries)
    recalls, rr = [], []
    for ex in Q:
        q, must = ex["q"], ex["must_contain"]
        qv = model.encode([q], convert_to_numpy=True, normalize_embeddings=True)
        dist, idx = nn.kneighbors(qv, return_distance=True)
        ids = idx[0]
        texts = [metas[int(i)]["text"] for i in ids]
        flags = [hit(t, must) for t in texts]
        # Recall@k: 1 if any retrieved contains all must_contain
        recalls.append(1.0 if any(flags) else 0.0)
        # Reciprocal rank
        rank = next((i+1 for i, ok in enumerate(flags) if ok), None)
        rr.append(1.0/rank if rank else 0.0)

    print(f"Recall@{args.k}: {np.mean(recalls):.3f} | MRR: {np.mean(rr):.3f}")

if __name__ == "__main__":
    main()
