## ИИ-агент на RAG-системе для работы с ГОСТами

### Технологии
- LangChain: работа с чанками
- ChromaDB: векторная база данных
- Sentence Transformers: для модели эмбеддингов
- python-docx: парсинг документов

### Модели
- `intfloat/multilingual-e5-base` - модель для работы с эмбеддингами
- `LogisticRegression` - модель для классификации запросов (общий или по спецификации)

#### скачать/создать модели:
`python download_embedding_model.py`
`python scripts/train_classifier.py`