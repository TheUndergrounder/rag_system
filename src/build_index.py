import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import DocxParser
from src.database import VectorStoreManager
from src.config import DATA_DIR, DB_DIR
from src.embedding_manager import get_embedder


def build_vector_store(folder_path='./data', use_gpu=False):
    """
    Builds a vector database from all DOCX files in the given folder.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder {folder_path} does not exist")

    files = list(folder.glob("**/*.docx"))
    if not files:
        print(f"No .docx files found in folder {folder_path}")
        return None

    print(f"Found {len(files)} files")

    parser = DocxParser()
    all_elements = []

    for file_path in files:
        try:
            print(f"Parsing: {file_path.name}")
            elements = parser.process_docx(str(file_path))
            all_elements.extend(elements)
        except Exception as e:
            print(f"Error: {e}")

    if not all_elements:
        print("Failed to extract a single element from the documents")
        return None

    print(f"\nTotal extracted: {len(all_elements)} elements")

    # Use the embedder singleton
    embedder = get_embedder()
    store_manager = VectorStoreManager(embedder=embedder)
    print('Embeddings model initialized')
    vector_db = store_manager.create_store(all_elements)
    return vector_db

if __name__=='__main__':
    build_vector_store(use_gpu=True)
