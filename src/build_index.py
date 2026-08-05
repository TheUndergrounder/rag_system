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
    Строит векторную базу из всех DOCX файлов в указанной папке.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Папки {folder_path} не существует")
    
    files = list(folder.glob("**/*.docx"))
    if not files:
        print(f"В папке {folder_path} не найдено .docx файлов")
        return None
    
    print(f"Найдено {len(files)} файлов")
    
    parser = DocxParser()
    all_elements = []
    
    for file_path in files:
        try:
            print(f"Парсинг: {file_path.name}")
            elements = parser.process_docx(str(file_path))
            all_elements.extend(elements)
        except Exception as e:
            print(f"Ошибка: {e}")
    
    if not all_elements:
        print("Не удалось извлечь ни одного элемента из документов")
        return None
    
    print(f"\nВсего извлечено: {len(all_elements)} элементов")
    
    # Используем синглтон эмбеддера
    embedder = get_embedder()
    store_manager = VectorStoreManager(embedder=embedder)
    print('Модель эмбеддингов инициализирована')
    vector_db = store_manager.create_store(all_elements)
    return vector_db

if __name__=='__main__':
    build_vector_store(use_gpu=True)
