## ИИ-агент на RAG-системе для работы с ГОСТами

### Технологии
- LangChain: работа с чанками
- ChromaDB: векторная база данных
- Sentence Transformers: для модели эмбеддингов
- python-docx: парсинг документов

### Модели
- `intfloat/multilingual-e5-base` - модель для работы с эмбеддингами
- `LogisticRegression` (scikit-learn) - модель для классификации запросов (общий или по спецификации)
- `IlyaGusev/saiga_llama3_8b` - LLM для генерация ответов на основе найденных документов

#### скачать/создать модели:
`python scripts/download_models.py`
`python scripts/train_classifier.py`