import os
import re

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table

from langchain_core.documents import Document as LangchainDocument


class Parser:
    def __init__(self):
        pass

    def _table_to_markdown(self, table):
        """Converts a docx table into valid Markdown"""
        markdown_rows = []
        for i, row in enumerate(table.rows):
            cells = [cell.text.strip().replace('\n', ' ') for cell in row.cells]
            if any(cells):
                markdown_rows.append("| " + " | ".join(cells) + " |")
                if i == 0:
                    markdown_rows.append("|" + "---|" * len(cells))
        return "\n".join(markdown_rows) if markdown_rows else None

    def process_docx(self, docx_path) -> list[LangchainDocument]:
        """
        Parses the document element by element.
        Returns a list of LangchainDocument where tables and text are separated from the start.
        """
        if not os.path.exists(docx_path):
            raise FileNotFoundError(f"Файл {docx_path} не найден")

        filename = os.path.basename(docx_path)
        doc = Document(docx_path)
        extracted_docs = []

        current_heading = "Introduction"

        for element in doc.element.body:
            if element.tag.endswith('p'):
                p = Paragraph(element, doc)
                text = p.text.strip()
                if not text:
                    continue

                if p.style.name.startswith('Heading') or (text[0].isdigit() and len(text) < 30):
                    current_heading = text
                    continue
                if text.startswith('Drawing'):
                    continue

                extracted_docs.append(LangchainDocument(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "type": "text",
                        "heading": current_heading
                    }
                ))

            elif element.tag.endswith('tbl'):
                t = Table(element, doc)
                md_table = self._table_to_markdown(t)

                if md_table:
                    extracted_docs.append(LangchainDocument(
                        page_content=f"### Table: {current_heading}\n{md_table}",
                        metadata={
                            "source": filename,
                            "type": "table",
                            "heading": current_heading
                        }
                    ))

        return extracted_docs

    def process_md(self, md_path) -> list[LangchainDocument]:

        if not os.path.exists(md_path):
            raise FileNotFoundError(f"File {md_path} not found")

        filename = os.path.basename(md_path)
        with open(md_path, encoding="utf-8") as f:
            lines = f.read().splitlines()

        extracted_docs = []
        current_heading = "Introduction"
        heading_path = {}

        block = []
        block_is_table = False

        def flush():
            """Turns the collected block into a LangchainDocument and clears the block."""
            nonlocal block, block_is_table
            if block:
                text = "\n".join(block).strip()
                if text:
                    if block_is_table:
                        extracted_docs.append(LangchainDocument(
                            page_content=f"### Table: {current_heading}\n{text}",
                            metadata={"source": filename, "type": "table", "heading": current_heading}
                        ))
                    else:
                        extracted_docs.append(LangchainDocument(
                            page_content=text,
                            metadata={"source": filename, "type": "text", "heading": current_heading}
                        ))
            block = []
            block_is_table = False

        for line in lines:
            stripped = line.strip()

            m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if m:
                flush()
                level, title = len(m.group(1)), m.group(2).strip()
                heading_path = {lvl: t for lvl, t in heading_path.items() if lvl < level}
                heading_path[level] = title
                parts = [heading_path[lvl] for lvl in sorted(heading_path) if lvl > 1]
                current_heading = " > ".join(parts) if parts else heading_path[1] if 1 in heading_path else title
                continue

            if not stripped:
                flush()
                continue

            if stripped.startswith(">"):
                stripped = stripped.lstrip("> ").strip()
                line = stripped

            is_table_line = stripped.startswith("|")
            if block and is_table_line != block_is_table:
                flush()
            if not block:
                block_is_table = is_table_line
            block.append(line.rstrip())

        flush()
        return extracted_docs

    def process_files(self, path) -> list[LangchainDocument]:
        """Chooses the right parser by file extension."""
        ext = os.path.splitext(path)[1].lower()
        if ext == ".docx":
            return self.process_docx(path)
        elif ext in (".md", ".txt"):
            return self.process_md(path)
        raise ValueError(f"Unsupported file type: {path}")