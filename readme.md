# AI Agent on a RAG System for Working with GOST Standards

## Technologies

- LangChain: chunk handling
- ChromaDB: vector database
- Sentence Transformers: for the embeddings model
- python-docx: document parsing

## Models

- `intfloat/multilingual-e5-base` - model for working with embeddings
- `LogisticRegression` (scikit-learn) - model for classifying queries (general or specification-related)
- `IlyaGusev/saiga_llama3_8b` - LLM for generating answers based on the retrieved documents

### Download and prepare models

```powershell
python scripts/download_models.py
python scripts/train_classifier.py
```

## PDF ingestion and conversion

The indexer accepts PDFs and converts their text and tables to Markdown in memory
before parsing and chunking. See [the PDF conversion guide](scripts/README_pdf_to_md.md)
for installation, indexing scans with local OCR, and exporting Markdown for review.
