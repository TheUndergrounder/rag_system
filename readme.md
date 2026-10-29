## AI Agent on a RAG System for Working with GOST Standards

### Technologies
- LangChain: chunk handling
- ChromaDB: vector database
- Sentence Transformers: for the embeddings model
- python-docx: document parsing

### Models
- `intfloat/multilingual-e5-base` - model for working with embeddings
- `LogisticRegression` (scikit-learn) - model for classifying queries (general or specification-related)
- `IlyaGusev/saiga_llama3_8b` - LLM for generating answers based on the retrieved documents

#### download/create models:
`python scripts/download_models.py`
`python scripts/train_classifier.py`
