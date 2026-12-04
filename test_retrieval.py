import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(
    path="./medical_chroma_db"
)
collection = client.get_collection(
    name="medical_documents"
)
print("Database has been loaded")
print("Total chunks:", collection.count())

query = "What are the risk factors associated with ovarian cancer?"

query_embedding = model.encode(
    query,
    normalize_embeddings=True
).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

for i, text in enumerate(results["documents"][0]):

    print(f"\n{'='*80}")
    print(f"RESULT {i+1}")

    print("\nDistance:", results["distances"][0][i])

    print("\nDocument ID:",
          results["metadatas"][0][i]["document_id"])

    print("\nRetrieved content:")
    print(text)

    print("="*80)
