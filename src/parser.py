import os

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table

from langchain_core.documents import Document as LangchainDocument


class DocxParser:
    def __init__(self):
        pass
        
    def _table_to_markdown(self, table):
        """Конвертирует таблицу docx в валидный Markdown"""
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
        Поэлементно разбирает документ.
        Возвращает список LangchainDocument, где таблицы и текст разделены изначально.
        """
        if not os.path.exists(docx_path):
            raise FileNotFoundError(f"Файл {docx_path} не найден")

        filename = os.path.basename(docx_path)
        doc = Document(docx_path)
        extracted_docs = []
        
        current_heading = "Введение"

        for element in doc.element.body:
            # абзац
            if element.tag.endswith('p'):
                p = Paragraph(element, doc)
                text = p.text.strip()
                if not text:
                    continue
                    
                # Если это заголовок (отслеживаем по стилю или по иерархии)
                if p.style.name.startswith('Heading') or (text[0].isdigit() and len(text) < 30):
                    current_heading = text
                    continue
                if text.startswith('Рисунок '):
                    continue
                
                # Создаем документ для текста
                extracted_docs.append(LangchainDocument(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "type": "text",
                        "heading": current_heading
                    }
                ))
                
            # таблица
            elif element.tag.endswith('tbl'):
                t = Table(element, doc)
                md_table = self._table_to_markdown(t)
                
                if md_table:
                    extracted_docs.append(LangchainDocument(
                        page_content=f"### Таблица раздел: {current_heading}\n{md_table}",
                        metadata={
                            "source": filename,
                            "type": "table",
                            "heading": current_heading
                        }
                    ))

        return extracted_docs