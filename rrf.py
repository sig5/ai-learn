from data import docs
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# ── Build both indexes ───────────────────────────────────────
print("⏳ Building indexes...")

texts     = [doc["text"] for doc in docs]
tokenized = [text.lower().split() for text in texts]
bm25      = BM25Okapi(tokenized)

encoder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = encoder.encode(texts, show_progress_bar=False)

client = QdrantClient(":memory:")
client.create_collection(
    collection_name="wiki",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)
client.upsert(
    collection_name="wiki",
    points=[
        PointStruct(id=d["id"], vector=embeddings[i].tolist(), payload=d)
        for i, d in enumerate(docs)
    ]
)
print("✅ Both indexes ready\n")


# ── RRF fusion ───────────────────────────────────────────────
def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores = {}
    for ranked_list in rankings:
        for rank, doc_id in enumerate(ranked_list):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── Three search modes ───────────────────────────────────────
def bm25_search(query: str, top_k: int = 5) -> list[dict]:
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    top_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"title": docs[i]["title"], "score": round(scores[i], 4)} for i in top_ids]


def dense_search(query: str, top_k: int = 5) -> list[dict]:
    vec = encoder.encode(query).tolist()
    results = client.query_points(
        collection_name="wiki", query=vec, limit=top_k
    ).points
    return [{"title": r.payload["title"], "score": round(r.score, 4)} for r in results]


def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    # Dense — get top 20 candidates
    vec = encoder.encode(query).tolist()
    dense_results = client.query_points(
        collection_name="wiki", query=vec, limit=20
    ).points
    dense_ids = [r.id for r in dense_results]

    # BM25 — get top 20 candidates
    tokens   = query.lower().split()
    bm25_scores = bm25.get_scores(tokens)
    sparse_ids  = sorted(range(len(bm25_scores)),
                         key=lambda i: bm25_scores[i], reverse=True)[:20]

    # Fuse
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids])

    results = []
    for doc_id, rrf_score in fused[:top_k]:
        results.append({
            "title":     docs[doc_id]["title"],
            "rrf_score": round(rrf_score, 4)
        })
    return results


# ── Experiment ───────────────────────────────────────────────
queries = [
    "theory of relativity and gravity",        # semantic — dense should win
    "Aldous Huxley biography",                  # keyword-heavy — BM25 should win
    "how computers process information",        # balanced — hybrid should win
]

for q in queries:
    print(f"{'='*58}")
    print(f"QUERY: {q}")

    print(f"\n  🔵 BM25 only:")
    for r in bm25_search(q):
        print(f"     {r['score']:>7} | {r['title']}")

    print(f"\n  🟣 Dense only:")
    for r in dense_search(q):
        print(f"     {r['score']:>7} | {r['title']}")

    print(f"\n  🟢 Hybrid (RRF):")
    for r in hybrid_search(q):
        print(f"     {r['rrf_score']:>7} | {r['title']}")
    print()