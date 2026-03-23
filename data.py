from datasets import load_dataset

print("⏳ Loading dataset...")

dataset = load_dataset(
    "wikimedia/wikipedia",
    "20231101.en",
    split="train",
    streaming=True,   # streams instead of downloading 20GB
    trust_remote_code=True
)

docs = []
for i, item in enumerate(dataset):
    if i >= 500:
        break
    docs.append({
        "id":    i,
        "title": item["title"],
        "text":  item["text"][:500]
    })

print(f"✅ Loaded {len(docs)} documents")
print(f"📄 First doc title : {docs[0]['title']}")
print(f"📄 First doc preview: {docs[0]['text'][:100]}...")