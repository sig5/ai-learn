from data import docs
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np

print("⏳ Loading embedding model...")
encoder = SentenceTransformer("all-MiniLM-L6-v2")
# Downloads ~90MB on first run — subsequent runs are instant

print(f"✅ Model loaded")
print(f"📐 Embedding dimensions: {encoder.get_sentence_embedding_dimension()}")

# ── Step 1: Embed all documents ──────────────────────────────
print("\n⏳ Embedding 500 documents...")
texts = [doc["text"] for doc in docs]
embeddings = encoder.encode(texts, show_progress_bar=True)

print(f"✅ Embeddings shape : {embeddings.shape}")
print(f"📐 One vector preview: {embeddings[0][:6].round(4)}...")

# ── Step 2: Verify cosine math on two docs ───────────────────
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Compare doc 0 with itself, and with doc 1
self_sim   = cosine(embeddings[0], embeddings[0])
neighbor   = cosine(embeddings[0], embeddings[1])

print(f"\n🔬 Cosine sanity check:")
print(f"  doc[0] vs itself  → {self_sim:.4f}  (should be 1.0)")
print(f"  doc[0] vs doc[1]  → {neighbor:.4f}  ({docs[0]['title']} vs {docs[1]['title']})")

# ── Step 3: Build Qdrant in-memory index ─────────────────────
print("\n⏳ Building Qdrant index...")
client = QdrantClient(":memory:")

client.create_collection(
    collection_name="wiki",
    vectors_config=VectorParams(
        size=encoder.get_sentence_embedding_dimension(),
        distance=Distance.COSINE
    )
)

points = [
    PointStruct(
        id=doc["id"],
        vector=embeddings[i].tolist(),
        payload=doc
    )
    for i, doc in enumerate(docs)
]

client.upsert(collection_name="wiki", points=points)
print(f"✅ Qdrant index ready — {len(points)} vectors stored")

# ── Step 4: Test a semantic query ────────────────────────────
query = "theory of relativity and gravity"
query_vec = encoder.encode(query).tolist()

results = client.query_points(
    collection_name="wiki",
    query=query_vec,
    limit=3
).points

print(f"\n🔍 Query: '{query}'")
print(f"Top 3 Dense results:")
for i, r in enumerate(results, 1):
    print(f"  #{i} | score: {r.score:.4f} | {r.payload['title']}")