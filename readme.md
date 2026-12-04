Medical RAG
This project focuses on building a medical information retrieval system using semantic chunking, text embeddings and ChromaDB.
The aim is to retrieve relevant information from medical documents based on a user's query.
Dataset used : https://huggingface.co/datasets/GraphRAG-Bench/GraphRAG-Bench

Technologies Used
Python
LangChain
Sentence Transformers
ChromaDB

Project Workflow : 
The medical corpus is first loaded and processed.
Semantic chunking is used to divide the documents into meaningful segments instead of splitting them at arbitrary character lengths.
The all-MiniLM-L6-v2 model converts these chunks into numerical embeddings.
The generated embeddings are normalized and stored in ChromaDB for efficient similarity search.
When a user submits a query, it is converted into an embedding using the same model. ChromaDB then retrieves the most relevant chunks based on cosine similarity.

Semantic Chunking : 
I used LangChain's SemanticChunker to divide the medical documents into semantically meaningful chunks.
The percentile breakpoint strategy was used with a threshold of 90 to identify suitable splitting points based on semantic differences between text segments.

Embedding Generation : 
The all-MiniLM-L6-v2 model from Sentence Transformers is used to generate embeddings.
Each chunk is converted into a 384-dimensional vector.
The embeddings are normalized before being stored in ChromaDB.
Each chunk also contains metadata such as its document ID, chunk ID and corpus name.

Vector Database and Retrieval : 
ChromaDB is used for persistent storage of document chunks and their corresponding embeddings.
Cosine distance is used to compare query embeddings with the stored document embeddings.
For every query, the system retrieves the top 5 most relevant chunks along with their similarity distances and metadata.

Performance Evaluation : 
The system was tested using 100 requests. I measured embedding generation time, database retrieval time and total query processing time.

| Component | P50 | P70 | P100 |
|-----------|-----|-----|------|
| Embedding | 6.82 ms | 7.75 ms | 40.30 ms |
| Retrieval | 1.92 ms | 2.01 ms | 4.30 ms |
| Total | 8.69 ms | 9.57 ms | 42.44 ms |

P50 represents median latency, P70 represents the 70th percentile and P100 represents the maximum observed latency.
## Running the Project

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

Run the database test:

```bash
python test_db.py
```

Test the retrieval system:

```bash
python test_retrieval.py
```

Run the latency benchmark:

```bash
python benchmark.py
```

Disclaimer
This project was developed for educational purposes to explore semantic search, embeddings and vector databases. It is not intended to provide medical diagnoses or replace professional medical advice.
