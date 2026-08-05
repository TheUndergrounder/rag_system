import shutil
import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangchainDocument
from langchain_core.embeddings import Embeddings

from src.config import DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, DEVICE
from src.embedding_manager import get_embedder


class VectorStoreManager:
    def __init__(self, embedder=None, use_gpu=None):
        """
        Используется для работы с chroma_db
        """
        if embedder is None:
            embedder = get_embedder()
        self.embedder = embedder

        # Адаптируем к интерфейсу LangChain
        class EmbeddingsWrapper(Embeddings):
            def embed_documents(self, texts):
                prefixed_texts = [f"passage: {t}" for t in texts]
                return embedder.encode(prefixed_texts).tolist()

            def embed_query(self, text):
                return embedder.encode([f"query: {text}"])[0].tolist()

        self.embeddings = EmbeddingsWrapper()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        self.vectordb = None

    def clear_store(self):
        """Полностью удаляет векторную базу данных с диска."""
        print(f"Очистка векторной базы в '{DB_DIR}'")
        self.vectordb = None
        if os.path.exists(DB_DIR):
            try:
                shutil.rmtree(DB_DIR)
                print(f"Папка '{DB_DIR}' удалена.")
            except Exception as e:
                print(f"Не удалось удалить папку: {e}")
        else:
            print("База данных не найдена на диске.")

    def load(self):
        """Загружает существующую векторную базу из папки DB_DIR."""
        if not os.path.exists(DB_DIR):
            print(f"База не найдена в {DB_DIR}")
            return None
        try:
            print(f"Загрузка базы из {DB_DIR}")
            self.vectordb = Chroma(
                persist_directory=DB_DIR,
                embedding_function=self.embeddings
            )
            print("База загружена")
            return self.vectordb
        except Exception as e:
            print(f"Ошибка загрузки базы: {e}")
            return None

    def _split_and_format_buffer(self, text_list, heading, source):
        """Склеивает список строк, режет на чанки и добавляет метаданные."""
        full_section_text = "\n".join(text_list)
        if len(full_section_text.strip()) < 50:
            return []
        temp_doc = LangchainDocument(
            page_content=full_section_text,
            metadata={"source": source, "heading": heading, "type": "text"}
        )
        local_chunks = self.text_splitter.split_documents([temp_doc])
        for lc in local_chunks:
            lc.page_content = f"Раздел: {heading}\n{lc.page_content}"
        return local_chunks

    def _merge_small_chunks(self, chunks, min_length=500):
        """
        Объединяет короткие чанки для улучшения качества контекста.

        Логика объединения:
        1. Короткие текстовые чанки склеиваются друг с другом (даже из разных разделов)
        2. Короткие текстовые чанки присоединяются к соседним таблицам (если есть)
        3. Таблицы всегда остаются отдельными, но могут получить дополнительный текстовый контекст
        """
        if not chunks:
            return chunks

        merged = []
        i = 0

        while i < len(chunks):
            current = chunks[i]

            # ---- Обработка таблиц ----
            if current.metadata.get('type') == 'table':
                # Проверяем ПРЕДЫДУЩИЙ чанк (если он текстовый и короткий)
                if (i > 0 and
                        merged and
                        merged[-1].metadata.get('type') == 'text' and
                        len(merged[-1].page_content) < min_length):

                    # Забираем предыдущий текстовый чанк из merged
                    prev_text = merged.pop()

                    # Объединяем текст с таблицей (текст сверху)
                    combined_content = f"{prev_text.page_content}\n\n{current.page_content}"

                    # Метаданные: заголовок берём из текста (если есть), иначе из таблицы
                    meta = current.metadata.copy()
                    if prev_text.metadata.get('heading') and prev_text.metadata.get('heading') != 'Без раздела':
                        meta['heading'] = prev_text.metadata['heading']
                    if prev_text.metadata.get('source'):
                        # Если источники разные, сохраняем оба
                        if meta.get('source') != prev_text.metadata['source']:
                            meta['source'] = f"{prev_text.metadata['source']} / {meta.get('source', '')}"

                    # Создаём объединённый документ (тип оставляем 'table', т.к. основная информация в таблице)
                    meta['type'] = 'table'
                    new_doc = LangchainDocument(page_content=combined_content, metadata=meta)
                    merged.append(new_doc)
                    i += 1
                    continue

                # Проверяем СЛЕДУЮЩИЙ чанк (если он текстовый и короткий)
                elif (i + 1 < len(chunks) and
                      chunks[i + 1].metadata.get('type') == 'text' and
                      len(chunks[i + 1].page_content) < min_length):

                    # Объединяем таблицу с текстом (текст снизу)
                    next_text = chunks[i + 1]
                    combined_content = f"{current.page_content}\n\n{next_text.page_content}"

                    # Метаданные: заголовок берём из таблицы
                    meta = current.metadata.copy()
                    meta['type'] = 'table'

                    new_doc = LangchainDocument(page_content=combined_content, metadata=meta)
                    merged.append(new_doc)
                    i += 2  # пропускаем и таблицу, и текст
                    continue

                # Иначе просто добавляем таблицу
                merged.append(current)
                i += 1
                continue

            if current.metadata.get('type') == 'text':
                # Собираем группу подряд идущих текстовых чанков
                group = [current]
                total_len = len(current.page_content)
                j = i + 1

                while j < len(chunks) and chunks[j].metadata.get('type') == 'text':
                    # Если добавление следующего чанка не превысит min_length – объединяем
                    if total_len + len(chunks[j].page_content) <= min_length:
                        group.append(chunks[j])
                        total_len += len(chunks[j].page_content)
                        j += 1
                    else:
                        break

                if len(group) == 1 and len(group[0].page_content) >= min_length:
                    merged.append(group[0])
                    i += 1
                    continue

                # Склеиваем группу
                combined_content = "\n".join(doc.page_content for doc in group)

                # Объединяем заголовки (берём уникальные)
                headings = []
                sources = []
                for doc in group:
                    h = doc.metadata.get('heading', '')
                    if h and h not in headings:
                        headings.append(h)
                    s = doc.metadata.get('source', '')
                    if s and s not in sources:
                        sources.append(s)

                combined_heading = " / ".join(headings) if headings else "Без раздела"
                combined_source = " / ".join(sources) if sources else "неизвестно"

                meta = group[0].metadata.copy()
                meta['heading'] = combined_heading
                meta['source'] = combined_source
                meta['type'] = 'text'

                new_doc = LangchainDocument(page_content=combined_content, metadata=meta)
                merged.append(new_doc)
                continue

            merged.append(current)
            i += 1

        return merged

    def create_store(self, all_elements):
        """Сборка базы с агрегацией мелких абзацев по разделам."""
        chunks = []
        current_heading = None
        current_source = None
        buffered_text = []

        for doc in all_elements:
            if doc.metadata["type"] == "table":
                if buffered_text:
                    chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))
                    buffered_text = []
                chunks.append(doc)
                continue

            if doc.metadata["heading"] != current_heading or doc.metadata["source"] != current_source:
                if buffered_text:
                    chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))
                    buffered_text = []
                current_heading = doc.metadata["heading"]
                current_source = doc.metadata["source"]

            buffered_text.append(doc.page_content)

        if buffered_text:
            chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))

        chunks = self._merge_small_chunks(chunks, min_length=500)

        print(f"Чанков после оптимизации: {len(chunks)}")

        self.clear_store()

        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=DB_DIR
        )
        print(f"Векторная база сохранена в {DB_DIR}\n")
        return self.vectordb