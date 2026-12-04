
import chromadb
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Load model and database
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="./medical_chroma_db"
)

collection = client.get_collection(
    name="medical_documents"
)

# Benchmark questions
queries = [
    "What are the risk factors associated with ovarian cancer?",
    "What are the common symptoms of breast cancer?",
    "How is leukemia diagnosed?",
    "What are the symptoms of adrenal tumors?",
    "What treatments are available for cervical cancer?"
]

# Warm-up
model.encode("Warmup query")

records = []

# Run each query multiple times
for query in queries:

    for iteration in range(20):

        start_total = time.perf_counter()

        # Measure embedding latency
        start_embedding = time.perf_counter()

        query_embedding = model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        embedding_time = (
            time.perf_counter() - start_embedding
        ) * 1000

        # Measure retrieval latency
        start_retrieval = time.perf_counter()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        retrieval_time = (
            time.perf_counter() - start_retrieval
        ) * 1000

        total_time = (
            time.perf_counter() - start_total
        ) * 1000

        records.append({
            "query": query,
            "iteration": iteration + 1,
            "embedding_ms": embedding_time,
            "retrieval_ms": retrieval_time,
            "total_ms": total_time
        })

# Convert to DataFrame
df = pd.DataFrame(records)

# Calculate percentiles
metrics = ["embedding_ms", "retrieval_ms", "total_ms"]

for metric in metrics:

    values = df[metric]

    print(f"\n{metric.upper()}")

    print("P50:", round(np.percentile(values, 50), 2), "ms")
    print("P70:", round(np.percentile(values, 70), 2), "ms")
    print("P100:", round(np.percentile(values, 100), 2), "ms")

# Save benchmark results
df.to_csv("latency_results.csv", index=False)

print("\nBenchmark completed!")
print("Total requests:", len(df))

import chromadb
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Load model and database
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="./medical_chroma_db/medical_chroma_db"
)

collection = client.get_collection(
    name="medical_documents"
)

# Benchmark questions
queries = [
    "What are the risk factors associated with ovarian cancer?",
    "What are the common symptoms of breast cancer?",
    "How is leukemia diagnosed?",
    "What are the symptoms of adrenal tumors?",
    "What treatments are available for cervical cancer?"
]

# Warm-up
model.encode("Warmup query")

records = []

# Run each query multiple times
for query in queries:

    for iteration in range(20):

        start_total = time.perf_counter()

        # Measure embedding latency
        start_embedding = time.perf_counter()

        query_embedding = model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        embedding_time = (
            time.perf_counter() - start_embedding
        ) * 1000

        # Measure retrieval latency
        start_retrieval = time.perf_counter()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        retrieval_time = (
            time.perf_counter() - start_retrieval
        ) * 1000

        total_time = (
            time.perf_counter() - start_total
        ) * 1000

        records.append({
            "query": query,
            "iteration": iteration + 1,
            "embedding_ms": embedding_time,
            "retrieval_ms": retrieval_time,
            "total_ms": total_time
        })

# Convert to DataFrame
df = pd.DataFrame(records)

# Calculate percentiles
metrics = ["embedding_ms", "retrieval_ms", "total_ms"]

for metric in metrics:

    values = df[metric]

    print(f"\n{metric.upper()}")

    print("P50:", round(np.percentile(values, 50), 2), "ms")
    print("P70:", round(np.percentile(values, 70), 2), "ms")
    print("P100:", round(np.percentile(values, 100), 2), "ms")

# Save benchmark results
df.to_csv("latency_results.csv", index=False)

print("\nBenchmark completed!")
print("Total requests:", len(df))
