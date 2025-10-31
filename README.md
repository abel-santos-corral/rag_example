# RAG System - Retrieval-Augmented Generation

Complete RAG (Retrieval-Augmented Generation) system implementation using Python and Ollama.

## Features

- Document chunking and processing
- Vector embeddings with sentence-transformers
- ChromaDB vector store
- Context retrieval
- LLM-based generation with Ollama
- Quality evaluation metrics
- Interactive Q&A mode

## Prerequisites

- Python 3.8 or higher
- Ollama installed and running

## Installation

### 1. Install Python Dependencies

Using pip:
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install langchain langchain-community chromadb sentence-transformers ollama numpy
```

### 2. Install Ollama

Download and install Ollama from: [https://ollama.ai](https://ollama.ai)

### 3. Download the LLM Model

After installing Ollama, pull the required model:
```bash
ollama pull llama3.2
```

## Usage

### Run the Complete System

```bash
python rag_system_complete.py
```

This will:
1. Process example documents about software architecture
2. Create vector embeddings and store them in ChromaDB
3. Run example queries demonstrating RAG capabilities
4. Optionally evaluate response quality
5. Optionally start an interactive Q&A session

### Interactive Mode

The system includes an interactive mode where you can ask questions about the indexed documents. Commands available:
- Type your question to get an answer
- `ayuda` - Show available commands
- `salir` - Exit the session

## Project Structure

```
.
├── README.md
├── requirements.txt
└── rag_system_complete.py
```

## System Components

- **DocumentProcessor**: Handles document chunking with configurable size and overlap
- **RAGVectorStore**: Manages vector embeddings and similarity search using ChromaDB
- **RAGSystem**: Main RAG pipeline orchestrating retrieval and generation
- **RAGEvaluator**: Quality metrics for faithfulness and answer relevancy

## Example Documents

The system comes preloaded with documents about:
- Hexagonal Architecture
- Event Sourcing
- CQRS (Command Query Responsibility Segregation)
- Domain-Driven Design (DDD)
- Microservices Architecture
- Clean Architecture

## Configuration

You can customize the RAG system by modifying parameters in `rag_system_complete.py`:

- `chunk_size`: Maximum size of text chunks (default: 400)
- `chunk_overlap`: Overlapping characters between chunks (default: 50)
- `k_documents`: Number of documents to retrieve (default: 3)
- `temperature`: LLM creativity parameter (default: 0.3)
- `model_name`: Ollama model to use (default: "llama3.2")

## Troubleshooting

**Ollama connection error:**
- Ensure Ollama is installed and running
- Check if the model is downloaded: `ollama list`

**Memory issues:**
- Reduce `chunk_size` parameter
- Use a smaller embedding model

**Slow performance:**
- Consider using GPU acceleration for embeddings
- Reduce the number of retrieved documents (`k_documents`)

## License

This is an educational project demonstrating RAG implementation.

## Author

Sistema RAG Avanzado - October 2025

---

## 🔢 How Similarity Scores are Calculated

### 1. **Embeddings (Vectors)**
When you index documents, the system uses:
```python
self.embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

This model converts each text into a **384-dimensional vector**:
- Your query: `[0.23, -0.45, 0.67, ..., 0.12]` (384 numbers)
- Each chunk: `[0.19, -0.42, 0.71, ..., 0.09]` (384 numbers)

### 2. **Distance Calculation**
When you perform a search:
```python
results = self.vectorstore.similarity_search_with_score(query, k=k)
```

ChromaDB calculates the **L2 (Euclidean) distance** between vectors:

```
distance = sqrt((v1[0]-v2[0])² + (v1[1]-v2[1])² + ... + (v1[383]-v2[383])²)
```

### 3. **Score Interpretation**

The score you see (e.g., `0.5915`) is the **L2 distance**:

- ✅ **Lower distance = Higher similarity**
- `0.0` = Identical (perfect match)
- `0.5915` = Quite similar
- `1.0+` = Less similar

**Visual guide:**
```
Score    Interpretation
------   ---------------
0.0-0.3  🟢 Very relevant
0.3-0.6  🟡 Relevant
0.6-1.0  🟠 Moderately relevant
1.0+     🔴 Less relevant
```

### 4. **Why 0.5915 specifically?**

For a query about hexagonal architecture:

```python
Query: "¿Qué es la arquitectura hexagonal y cuál es su objetivo?"
Chunk: "La arquitectura hexagonal, también conocida como..."
```

The model detects:
- ✅ Matching keywords: "arquitectura hexagonal", "objetivo"
- ✅ Similar semantic context: discussing the same topic
- ✅ Related conceptual structure

**Result:** distance of `0.5915` → relevant document but not identical

### 5. **In the code:**

```python
results = self.vectorstore.similarity_search_with_score(query, k=k)

return [
    {
        "content": doc.page_content,
        "similarity_score": float(score)  # <-- This is the 0.5915
    }
    for doc, score in results
]
```

ChromaDB returns a tuple `(document, score)` where `score` is the L2 distance displayed.

### 💡 Tip:
If you want to convert it to a more intuitive format (where higher = better):
```python
similarity_percentage = 1 / (1 + score)  # Values from 0 to 1
```

However, direct L2 distance is the standard in RAG systems and provides more precise information about how "close" vectors are in the 384-dimensional space.