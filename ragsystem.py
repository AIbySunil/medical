from google.colab import drive
drive.mount('/content/drive')

import os
import json
from huggingface_hub import hf_hub_download
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.documents import Document

# Create folder in Google Drive
folder_path = "/content/drive/MyDrive/GraphRAG/Corpus"

os.makedirs(folder_path, exist_ok=True)

# Download dataset directly into the folder
file_path = hf_hub_download(
    repo_id="GraphRAG-Bench/GraphRAG-Bench",
    filename="Datasets/Corpus/medical.json",
    repo_type="dataset",
    local_dir=folder_path
)

print("Downloaded successfully!")
print("File location:", file_path)

with open(file_path, "r", encoding="utf-8") as f:
    corpus = json.load(f)

print("Data type:", type(corpus))
print("Number of records:", len(corpus))
print("First record:", corpus[0])

len(corpus[0]["context"])

print("Data type:", type(corpus))
print("Total records:", len(corpus))

# Inspect the first record
print("\nFirst record:")
print(corpus[0] if isinstance(corpus, list) else list(corpus.items())[:1])

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

semantic_splitter = SemanticChunker(
    embeddings=embedding_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=90
)
documents = []

for i, item in enumerate(corpus):

    text = item["context"]

    chunks = semantic_splitter.split_text(text)

    for j, chunk in enumerate(chunks):

        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "document_id": f"medical_{i}",
                    "chunk_id": f"medical_{i}_chunk_{j}",
                    "corpus_name": item["corpus_name"]
                }
            )
        )

print("Total semantic chunks:", len(documents))

for doc in documents[:5]:

    print("Metadata:", doc.metadata)
    print("Chunk length:", len(doc.page_content))
    print("Content:", doc.page_content[:500])
    print("-" * 80)

for doc in documents[100:105]:

    print("Metadata:", doc.metadata)
    print("Chunk length:", len(doc.page_content))
    print("Content:", doc.page_content[:500])
    print("-" * 80)
#

# Extract chunk text
texts = [doc.page_content for doc in documents]

# Generate embeddings
embeddings = embedding_model.embed_documents(texts)

print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))

embedded_documents = []

for doc, vector in zip(documents, embeddings):
    embedded_documents.append({
        "chunk_id": doc.metadata["chunk_id"],
        "document_id": doc.metadata["document_id"],
        "corpus_name": doc.metadata["corpus_name"],
        "text": doc.page_content,
        "embedding": vector
    })

embedded_documents[0]

import chromadb

client = chromadb.PersistentClient(
    path="./medical_chroma_db"
)

print("Database initialized!")

collection = client.get_or_create_collection(
    name="medical_documents",
    metadata={"hnsw:space": "cosine"}
)

print("Collection created!")

collection.add(
    ids=[doc.metadata["chunk_id"] for doc in documents],
    documents=[doc.page_content for doc in documents],
    embeddings=embeddings,
    metadatas=[
        {
            "document_id": doc.metadata["document_id"],
            "corpus_name": doc.metadata["corpus_name"]
        }
        for doc in documents
    ]
)

print("Total stored chunks:", collection.count())
print("Expected chunks:", len(documents))

query = "What are the risk factors associated with ovarian cancer?"

query_embedding = embedding_model.embed_query(query)

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

for i, text in enumerate(results["documents"][0]):
    print(f"\nResult {i+1}")
    print("Distance:", results["distances"][0][i])
    print("Content:", text)
    print("-" * 80)

import shutil
import os

zip_path = shutil.make_archive(
    "/content/medical_chroma_db",
    "zip",
    root_dir="/content",
    base_dir="medical_chroma_db"
)

print("ZIP exists:", os.path.exists(zip_path))
print("ZIP location:", zip_path)
print("ZIP size (MB):", round(os.path.getsize(zip_path) / (1024 * 1024), 2))

from google.colab import files

files.download("/content/medical_chroma_db.zip")

