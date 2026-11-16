import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import Parser
from src.database import VectorStoreManager
from src.config import DATA_DIR, DB_DIR
from src.embedding_manager import get_embedder


def build_vector_store(folder_path='./data', use_gpu=False, *, pdf_options=None, recursive=True):
    """Index supported files; set recursive=False to restrict ingestion to the root."""

    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder {folder_path} does not exist")

    supported_extensions = {".doc", ".docx", ".md", ".pdf", ".txt"}
    files = sorted(
        p for p in folder.glob("**/*" if recursive else "*")
        if p.is_file()
        and p.suffix.lower() in supported_extensions
        and not p.name.startswith("~$")  # skip temporary Word lock files
    )
    if not files:
        print(f"No supported files (.doc, .docx, .md, .pdf, .txt) found in folder {folder_path}")
        return None

    print(f"Found {len(files)} files")

    parser = Parser()
    all_elements = []

    for file_path in files:
        try:
            print(f"Parsing: {file_path.name}")
            elements = parser.process_files(str(file_path), pdf_options=pdf_options)
            all_elements.extend(elements)
        except Exception as e:
            print(f"Error: {e}")

    if not all_elements:
        print("Failed to extract a single element from the documents")
        return None

    print(f"\nTotal extracted: {len(all_elements)} elements")

    embedder = get_embedder()
    store_manager = VectorStoreManager(embedder=embedder)
    print('Embeddings model initialized')
    vector_db = store_manager.create_store(all_elements)
    return vector_db

if __name__=='__main__':
    build_vector_store(use_gpu=True)
