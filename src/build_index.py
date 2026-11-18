import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import Parser
from src.database import VectorStoreManager
from src.config import DATA_DIR, DB_DIR, INDEX_SUBDIRS, SUPPORTED_EXTENSIONS
from src.embedding_manager import get_embedder


def build_vector_store(folder_path=DATA_DIR, use_gpu=False, *, pdf_options=None, include_subdirs=None):
    """Index supported files with the given conversion options for all PDFs.

    By default only the files directly in ``folder_path`` are indexed, which is
    the scope of the question benchmarks and the knowledge graph. Set
    ``INDEX_SUBDIRS=true`` (or ``include_subdirs=True``) to add subfolders such
    as ``data/bit``.
    """
    if include_subdirs is None:
        include_subdirs = INDEX_SUBDIRS

    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder {folder_path} does not exist")

    supported_extensions = set(SUPPORTED_EXTENSIONS)
    pattern = "**/*" if include_subdirs else "*"
    files = sorted(
        p for p in folder.glob(pattern)
        if p.is_file()
        and p.suffix.lower() in supported_extensions
        and not p.name.startswith("~$")  # skip temporary Word lock files
    )
    if not files:
        print(f"No supported files (.docx, .md, .pdf, .txt) found in folder {folder_path}")
        return None

    scope = "including subfolders" if include_subdirs else "top folder only"
    print(f"Found {len(files)} files ({scope})")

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
