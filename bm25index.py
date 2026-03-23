from data import docs
from rank_bm25 import BM25Okapi

print("⏳ Building BM25 index...")

tokens = [doc["text"].split() for doc in docs]

print(tokens[0][:10])  # Show first 10 tokens of the first doc for sanity check

bm25 = BM25Okapi(tokens)
print("✅ BM25 index built")

print(f"📐 Corpus size      : {bm25.corpus_size} docs")
print(f"📐 Avg doc length   : {bm25.avgdl:.1f} words")

query_tokens = ["gravity", "mass", "einstein"]
scores = bm25.get_scores(query_tokens)
print(scores)

top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
for i in top_indices:
    print(f"📄 {docs[i]['title']} (score: {scores[i]:.2f})")

# Verify IDF values feel right
import math

N = len(docs)  # 500

for term in query_tokens:
    # count how many docs contain this term
    df = sum(1 for token_list in tokens if term in token_list)
    idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
    print(f"  '{term}' → in {df} docs → IDF = {idf:.4f}")