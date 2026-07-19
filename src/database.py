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

        print(f"Чанков: {len(chunks)}")

        self.clear_store()

        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=DB_DIR
        )
        print(f"Векторная база сохранена в {DB_DIR}\n")
        return self.vectordb