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
                return embedder.encode(texts).tolist()

            def embed_query(self, text):
                instruction = "Represent this sentence for searching relevant passages: "
                return embedder.encode([instruction + text])[0].tolist()

        self.embeddings = EmbeddingsWrapper()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        self.vectordb = None

    def clear_store(self):
        print(f"Clearing vector database at '{DB_DIR}'")
        self.vectordb = None
        if os.path.exists(DB_DIR):
            try:
                shutil.rmtree(DB_DIR)
                print(f"Folder '{DB_DIR}' deleted.")
            except Exception as e:
                print(f"Failed to delete folder: {e}")
        else:
            print("Database not found on disk.")

    def load(self):
        if not os.path.exists(DB_DIR):
            print(f"Database not found at {DB_DIR}")
            return None
        try:
            print(f"Loading database from {DB_DIR}")
            self.vectordb = Chroma(
                persist_directory=DB_DIR,
                embedding_function=self.embeddings
            )
            print("Database loaded")
            return self.vectordb
        except Exception as e:
            print(f"Error loading database: {e}")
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
            lc.page_content = f"Section: {heading}\n{lc.page_content}"
        return local_chunks

    def _link_tables_with_references(self, chunks):
        """
        Finds text chunks that reference tables (e.g. "presented in table 6")
        and merges them with the corresponding table chunks.
        Returns a new list of chunks without duplicated references.
        """
        tables = {}
        for doc in chunks:
            if doc.metadata.get('type') == 'table':
                match = re.search(r'Table\s+(\d+)', doc.page_content)
                if match:
                    num = int(match.group(1))
                    tables[num] = doc

        refs = {}
        for doc in chunks:
            if doc.metadata.get('type') == 'text':
                match = re.search(r'table\s+(\d+)', doc.page_content, re.IGNORECASE)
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

        print(f"Linked {len(refs)} tables with text references.")
        return new_chunks

    def _merge_small_chunks(self, chunks, min_length=250):
        """
        Merges adjacent text chunks if their combined length is less than min_length.
        When joining, headings are merged only if they differ.
        """
        if not chunks:
            return chunks

        merged = []
        i = 0
        total = len(chunks)

        while i < total:
            current = chunks[i]

            # ---- Table ----
            if current.metadata.get('type') == 'table':
                if (i > 0 and merged and
                        merged[-1].metadata.get('type') == 'text' and
                        len(merged[-1].page_content) < min_length):

                    prev = merged.pop()
                    combined = f"{prev.page_content}\n\n{current.page_content}"
                    meta = current.metadata.copy()

                    # Take the heading from the text if it exists and is not empty
                    prev_heading = prev.metadata.get('heading', '')
                    meta['heading'] = prev_heading if prev_heading else meta.get('heading', '')

                    # Merge sources only if they differ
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

            # ---- Text ----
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

                # Combine the contents
                combined_content = "\n".join(doc.page_content for doc in group)

                # Merge headings: take the FIRST unique heading (not joined with /)
                heading = group[0].metadata.get('heading', '')
                # Check whether all headings are the same
                all_same = all(doc.metadata.get('heading', '') == heading for doc in group)
                if not all_same:
                    # If they differ, take the first non-empty one
                    for doc in group:
                        h = doc.metadata.get('heading', '')
                        if h:
                            heading = h
                            break

                # Merge sources: unique ones joined with /, if they differ
                sources = {}
                for doc in group:
                    s = doc.metadata.get('source', '')
                    if s:
                        sources[s] = True
                source = " / ".join(sources.keys()) if sources else "unknown"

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
        """Builds the database with aggregation of small paragraphs and linking of references to tables.

        Tables get their caption (the short line just above them) and a
        ``table_id``; every table row is also indexed as its own passage
        (see ``src/tables.py``).
        """
        from src import tables

        chunks = []
        row_chunks = []
        current_heading = None
        current_source = None
        buffered_text = []
        previous = None

        for doc in all_elements:
            if doc.metadata["type"] == "table":
                caption = ""
                if (previous is not None and previous.metadata.get("type") == "text"
                        and previous.metadata.get("source") == doc.metadata.get("source")
                        and tables.is_caption(previous.page_content)):
                    caption = previous.page_content.strip()
                    # The caption belongs to the table, not to the text before it.
                    if buffered_text and buffered_text[-1].strip() == caption:
                        buffered_text.pop()
                if buffered_text:
                    chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))
                    buffered_text = []
                text = doc.page_content
                if caption:
                    first, _, rest = text.partition("\n")
                    text = f"{first}\n{caption}\n{rest}" if first.startswith("### Table") else f"{caption}\n{text}"
                meta = dict(doc.metadata)
                meta["table_id"] = tables.table_id(meta.get("source", ""), meta.get("heading", ""), text)
                table_doc = LangchainDocument(page_content=text, metadata=meta)
                chunks.append(table_doc)
                row_chunks.extend(tables.row_documents(
                    lambda content, m: LangchainDocument(page_content=content, metadata=m),
                    text, {**meta, "table": text[:8000]}, caption))
                previous = doc
                continue

            if doc.metadata["heading"] != current_heading or doc.metadata["source"] != current_source:
                if buffered_text:
                    chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))
                    buffered_text = []
                current_heading = doc.metadata["heading"]
                current_source = doc.metadata["source"]

            buffered_text.append(doc.page_content)
            previous = doc

        if buffered_text:
            chunks.extend(self._split_and_format_buffer(buffered_text, current_heading, current_source))

        # 1. Link text references to tables
        chunks = self._link_tables_with_references(chunks)

        # 2. Merge the remaining short text chunks
        chunks = self._merge_small_chunks(chunks, min_length=250)
        print(f"Table rows indexed as separate passages: {len(row_chunks)}")
        chunks = chunks + row_chunks

        print(f"Chunks after optimization: {len(chunks)}")

        self.clear_store()

        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=DB_DIR
        )
        print(f"Vector database saved to {DB_DIR}\n")
        return self.vectordb
