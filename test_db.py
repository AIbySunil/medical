import chromadb

client = chromadb.PersistentClient(
    path="./medical_chroma_db"
)

collection = client.get_collection(
    name="medical_documents"
)

print("Database loaded successfully!")
print("Total stored chunks:", collection.count())
