"""
Скрипт для оценки качества эмбедингов
"""
import sys
import os
import random
import numpy as np
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__)) 
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from src.database import VectorStoreManager
from src.config import DB_DIR


def get_all_chunks(store_manager, limit=None):
    """
    Извлекает все чанки из базы.
    """
    if store_manager.vectordb is None:
        raise ValueError("База не загружена")
    
    try:
        collection = store_manager.vectordb._collection
        results = collection.get()
        
        documents = []
        for i in range(len(results['ids'])):
            doc_id = results['ids'][i]
            document = results['documents'][i] if results['documents'] else ""
            metadata = results['metadatas'][i] if results['metadatas'] else {}
            
            documents.append({
                'id': doc_id,
                'text': document,
                'metadata': metadata
            })
            
            if limit and i >= limit - 1:
                break
        
        return documents
    
    except Exception as e:
        print(f"Не удалось получить чанки: {e}")
        try:
            sample = store_manager.vectordb.similarity_search("", k=100)
            documents = []
            for i, doc in enumerate(sample):
                documents.append({
                    'id': f"chunk_{i}",
                    'text': doc.page_content,
                    'metadata': doc.metadata
                })
            return documents
        except:
            print("Не удалось извлечь чанки из базы")
            return []


def evaluate_retrieval(store_manager, k_values=[1, 3, 5, 10], num_queries=30, query_length=50, seed=42):
    """
    Оценка качества поиска.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print("Загрузка всех чанков из базы")
    all_chunks = get_all_chunks(store_manager)
    
    if not all_chunks:
        print("Не удалось загрузить чанки")
        return {}
    
    print(f"   Загружено {len(all_chunks)} чанков")
    
    # Выбираем случайные чанки для теста
    test_chunks = random.sample(all_chunks, min(num_queries, len(all_chunks)))
    
    results = {k: {'hits': 0} for k in k_values}
    all_ranks = []
    total_valid_queries = 0
    
    print(f"Запуск оценки на {len(test_chunks)} запросах")
    
    for idx, chunk in enumerate(tqdm(test_chunks, desc="Оценка")):
        text = chunk['text']
        query = text[:query_length].strip()
        
        total_valid_queries += 1
        
        try:
            max_k = max(k_values)
            search_results = store_manager.vectordb.similarity_search(query, k=max_k)
        except Exception as e:
            print(f"Ошибка поиска: {e}")
            continue
        
        rank = None
        for pos, doc in enumerate(search_results, start=1):
            if doc.page_content.strip() == text.strip():
                rank = pos
                break
        
        if rank is not None:
            all_ranks.append(rank)
        else:
            all_ranks.append(float('inf'))
        
        # Обновляем hit_rate для каждого k
        for k in k_values:
            if rank is not None and rank <= k:
                results[k]['hits'] += 1
    
    metrics = {}
    for k in k_values:
        hits = results[k]['hits']
        hit_rate = hits / total_valid_queries
        metrics[f'hit_rate@{k}'] = hit_rate
    
    reciprocal_ranks = [1.0 / r if r != float('inf') else 0.0 for r in all_ranks]
    mrr = np.mean(reciprocal_ranks)
    metrics['mrr'] = mrr
    
    valid_ranks = [r for r in all_ranks if r != float('inf')]
    avg_rank = np.mean(valid_ranks)
    metrics['avg_rank'] = avg_rank if avg_rank != float('inf') else -1
    
    metrics['total_queries'] = total_valid_queries
    metrics['total_chunks'] = len(all_chunks)
    
    return metrics


def print_metrics(metrics):
    """Красивый вывод метрик"""
    
    print("\n" + "="*60)
    print("Полученные метрики:")
    print(f"Тестовых запросов: {metrics.get('total_queries', 0)}")
    print("-"*60)
    
    for key, value in (metrics.items()):
        if key in ['total_queries', 'total_chunks']:
            continue
        else:
            print(f"{key:15} : {value:.4f}")


def main():
    print("Оценка качества поиска")
    print("="*60)
    
    # 1. Загружаем базу
    print("\nЗагрузка векторной базы")
    store_manager = VectorStoreManager(use_gpu=False)
    store_manager.load()
    if not store_manager.is_loaded:
        print("База не загружена.")
        return
    
    # 2. Параметры оценки
    k_values = [1, 3, 5, 10]
    num_queries = 50
    query_length = 150
    
    print(f"\nПараметры оценки:")
    print(f"- k_values: {k_values}")
    print(f"- Количество запросов: {num_queries}")
    print(f"- Длина запроса: {query_length} символов")
    
    # 3. Запуск оценки
    metrics = evaluate_retrieval(
        store_manager,
        k_values=k_values,
        num_queries=num_queries,
        query_length=query_length,
        seed=42
    )
    
    # 4. Вывод результатов
    print_metrics(metrics)


if __name__ == "__main__":
    main()