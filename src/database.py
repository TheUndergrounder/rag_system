import shutil
import os
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangchainDocument
from langchain_core.embeddings import Embeddings

from src.config import DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, DEVICE
from src.embedding_manager import get_embedder


class VectorStoreManager:
    def __init__(self, embedder=None, use_gpu=None):
        if embedder is None:
            embedder = get_embedder()
        self.embedder = embedder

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

    def _link_tables_with_references(self, chunks):
        """
        Находит текстовые чанки-ссылки на таблицы (например, "представлены в таблице 6")
        и объединяет их с соответствующими табличными чанками.
        Возвращает новый список чанков без дублирования ссылок.
        """
        tables = {}
        for doc in chunks:
            if doc.metadata.get('type') == 'table':
                match = re.search(r'Таблица\s+(\d+)', doc.page_content)
                if match:
                    num = int(match.group(1))
                    tables[num] = doc

        refs = {}
        for doc in chunks:
            if doc.metadata.get('type') == 'text':
                match = re.search(r'таблице?\s+(\d+)', doc.page_content, re.IGNORECASE)
                if match:
                    num = int(match.group(1))
                    if num in tables:
                        refs.setdefault(num, []).append(doc)

        if not refs:
            return chunks

        skip_indices = set()
        for num in refs.keys():
            table_doc = tables[num]
            for idx, doc in enumerate(chunks):
                if doc is table_doc:
                    skip_indices.add(idx)
                    break
            for ref_doc in refs[num]:
                for idx, doc in enumerate(chunks):
                    if doc is ref_doc:
                        skip_indices.add(idx)
                        break

        new_chunks = []
        for idx, doc in enumerate(chunks):
            if idx not in skip_indices:
                new_chunks.append(doc)

        for num, table_doc in tables.items():
            if num in refs and refs[num]:
                texts = [ref.page_content for ref in refs[num]]
                combined_text = "\n".join(texts)
                combined_content = f"{combined_text}\n\n{table_doc.page_content}"

                meta = table_doc.metadata.copy()
                if refs[num]:
                    meta['heading'] = refs[num][0].metadata.get('heading', meta.get('heading', ''))
                sources = set()
                for ref in refs[num]:
                    s = ref.metadata.get('source', '')
                    if s:
                        sources.add(s)
                if table_doc.metadata.get('source'):
                    sources.add(table_doc.metadata['source'])
                meta['source'] = " / ".join(sorted(sources))
                meta['type'] = 'table'

                new_doc = LangchainDocument(page_content=combined_content, metadata=meta)
                new_chunks.append(new_doc)

        print(f"Связано {len(refs)} таблиц с текстовыми ссылками.")
        return new_chunks

    def _merge_small_chunks(self, chunks, min_length=250):
        """
        Объединяет соседние текстовые чанки, если их суммарная длина меньше min_length.
        При склейке заголовки объединяются только если они разные.
        """
        if not chunks:
            return chunks

        merged = []
        i = 0
        total = len(chunks)

        while i < total:
            current = chunks[i]

            # ---- Таблица ----
            if current.metadata.get('type') == 'table':
                if (i > 0 and merged and
                        merged[-1].metadata.get('type') == 'text' and
                        len(merged[-1].page_content) < min_length):

                    prev = merged.pop()
                    combined = f"{prev.page_content}\n\n{current.page_content}"
                    meta = current.metadata.copy()

                    # Заголовок берём из текста, если он есть и не пустой
                    prev_heading = prev.metadata.get('heading', '')
                    meta['heading'] = prev_heading if prev_heading else meta.get('heading', '')

                    # Источник объединяем только если разные
                    prev_source = prev.metadata.get('source', '')
                    curr_source = meta.get('source', '')
                    if prev_source and prev_source != curr_source:
                        meta['source'] = f"{prev_source} / {curr_source}"
                    else:
                        meta['source'] = curr_source or prev_source

                    meta['type'] = 'table'
                    merged.append(LangchainDocument(page_content=combined, metadata=meta))
                    i += 1
                    continue

                if (i + 1 < total and
                        chunks[i + 1].metadata.get('type') == 'text' and
                        len(chunks[i + 1].page_content) < min_length):
                    combined = f"{current.page_content}\n\n{chunks[i + 1].page_content}"
                    meta = current.metadata.copy()
                    meta['type'] = 'table'
                    merged.append(LangchainDocument(page_content=combined, metadata=meta))
                    i += 2
                    continue

                merged.append(current)
                i += 1
                continue

            # ---- Текст ----
            if current.metadata.get('type') == 'text':
                group = [current]
                total_len = len(current.page_content)
                j = i + 1
                while j < total and chunks[j].metadata.get('type') == 'text':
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

                # Объединяем содержимое
                combined_content = "\n".join(doc.page_content for doc in group)

                # Объединяем заголовки: берём ПЕРВЫЙ уникальный заголовок (не через /)
                heading = group[0].metadata.get('heading', '')
                # Проверяем, все ли заголовки одинаковые
                all_same = all(doc.metadata.get('heading', '') == heading for doc in group)
                if not all_same:
                    # Если разные, берём первый непустой
                    for doc in group:
                        h = doc.metadata.get('heading', '')
                        if h:
                            heading = h
                            break

                # Объединяем источники: уникальные через /, если разные
                sources = {}
                for doc in group:
                    s = doc.metadata.get('source', '')
                    if s:
                        sources[s] = True
                source = " / ".join(sources.keys()) if sources else "неизвестно"

                meta = group[0].metadata.copy()
                meta['heading'] = heading
                meta['source'] = source
                meta['type'] = 'text'

                merged.append(LangchainDocument(page_content=combined_content, metadata=meta))
                i = j
                continue

            merged.append(current)
            i += 1

        return merged

    def create_store(self, all_elements):
        """Сборка базы с агрегацией мелких абзацев и привязкой ссылок к таблицам."""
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

        # 1. Привязываем текстовые ссылки к таблицам
        chunks = self._link_tables_with_references(chunks)

        # 2. Склеиваем оставшиеся короткие текстовые чанки
        chunks = self._merge_small_chunks(chunks, min_length=250)

        print(f"Чанков после оптимизации: {len(chunks)}")

        self.clear_store()

        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=DB_DIR
        )
        print(f"Векторная база сохранена в {DB_DIR}\n")
        return self.vectordb