import shutil
import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document as LangchainDocument
from transformers import AutoTokenizer, AutoModel
import torch

from src.config import DB_DIR, MODEL_NAME, CHUNK_SIZE, CHUNK_OVERLAP


class LocalEmbeddings:
    """Обертка для локальной модели с правильной загрузкой"""

    def __init__(self, model_path, device="cpu"):
        try:
            import ctypes
            import ctypes.wintypes
            buffer = ctypes.create_unicode_buffer(260)
            ctypes.windll.kernel32.GetShortPathNameW(str(model_path), buffer, 260)
            model_path = buffer.value
            print(f"Короткий путь Windows: {model_path}")
        except:
            pass

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True
        )
        self.model.to(device)
        self.model.eval()
        self.device = device

    def encode(self, texts, **kwargs):
        """Кодирует тексты в векторы"""
        if isinstance(texts, str):
            texts = [texts]

        # Токенизация
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        # Получаем эмбеддинги
        with torch.no_grad():
            outputs = self.model(**encoded)
            embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token

            # Нормализация
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()


class VectorStoreManager:
    def __init__(self, use_gpu=False):
        device = "cuda" if use_gpu else "cpu"

        model_path = Path(MODEL_NAME)

        if model_path.exists() and model_path.is_dir():
            print(f"Загрузка локальной модели из: {model_path}")
            try:
                import subprocess
                result = subprocess.run(
                    ['cmd', '/c', 'for %I in ("' + str(model_path) + '") do @echo %~sI'],
                    capture_output=True,
                    text=True,
                    shell=True
                )
                short_path = result.stdout.strip()
                if short_path and not ' ' in short_path:
                    model_path = Path(short_path)
                    print(f"Используем короткий путь: {model_path}")
            except:
                pass

            # Создаем локальные эмбеддинги
            local_emb = LocalEmbeddings(model_path, device)

            # Оборачиваем в формат, совместимый с LangChain
            from langchain_core.embeddings import Embeddings

            class EmbeddingsWrapper(Embeddings):
                def embed_documents(self, texts):
                    return local_emb.encode(texts).tolist()

                def embed_query(self, text):
                    return local_emb.encode([text])[0].tolist()

            self.embeddings = EmbeddingsWrapper()
        else:
            print(f"Загрузка модели из HuggingFace: {MODEL_NAME}")
            self.embeddings = HuggingFaceEmbeddings(
                model_name=MODEL_NAME,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        self.vectordb = None

    def clear_store(self):
        """Полностью удаляет векторную базу данных с диска и сбрасывает текущую сессию."""
        print(f"Очистка векторной базы в '{DB_DIR}'")
        self.vectordb = None

        if os.path.exists(DB_DIR):
            try:
                shutil.rmtree(DB_DIR)
                print(f"Папка '{DB_DIR}' удалена со всеми данными.")
            except Exception as e:
                print(f"Не удалось автоматически удалить папку базы данных: {e}")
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
            self.is_loaded = True
            print("База загружена")
            return self.vectordb
        except Exception as e:
            print(f"Ошибка загрузки базы: {e}")
            return None

    def _split_and_format_buffer(self, text_list, heading, source):
        """Вспомогательный метод: склеивает список строк, режет на чанки и добавляет метаданные"""
        full_section_text = "\n".join(text_list)

        if (len(full_section_text.strip()) < 30 and full_section_text[0].isdigit()) or (
                full_section_text.startswith('Рисунок')):
            return []
        if len(full_section_text.strip()) < 50:
            print(full_section_text)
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
