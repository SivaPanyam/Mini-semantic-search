import json

from src.bm25 import BM25Document, BM25Retriever


# Load your existing chunks
with open(
    "data/chunked_documents.json",
    "r",
    encoding="utf-8",
) as f:
    data = json.load(f)


print("Loaded data type:", type(data))

# Inspect the first item so we know the structure
if isinstance(data, list):
    print("Number of chunks:", len(data))
    print("First chunk:")
    print(data[0])
else:
    print("Data keys:", data.keys())