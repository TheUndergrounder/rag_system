# PDF to Markdown

The `pdf_to_md.py` script extracts text and tables from a local PDF and writes UTF-8 Markdown. The indexer uses the same converter in memory through `convert_pdf()`. Python 3.10 or newer is required. A separate Python 3.11 or 3.12 environment is recommended for Docling and OCR.

## Index PDFs directly

Run the following from the repository root in the project environment to index PDFs with a text layer.

```powershell
python -m pip install -r requirements-pdf.txt
python -m src.build_index
```

The indexer searches `data/` and its subfolders. It uses `pdfplumber` by default, passes the converted Markdown to the shared parser, and keeps the PDF filename in the chunk metadata. Conversion during indexing creates no Markdown or JSON files. If the folder contains both a PDF and its exported Markdown, the indexer processes both as separate sources.

For scans, install `requirements-pdf-ocr.txt` in the indexing environment and call the indexer with Docling and forced OCR. Docling uses RapidOCR in English by default.

```python
from src.build_index import build_vector_store

build_vector_store(folder_path="data", pdf_options={"engine": "docling", "ocr": "force"})
```

The options apply to every PDF in the selected folder. Direct indexing uses fresh conversion output. To include manual corrections, index the reviewed Markdown from the standalone converter.

## PDFs with a text layer

Run from the repository root:

```powershell
python -m pip install -r requirements-pdf.txt
python scripts/pdf_to_md.py "document.pdf" -o "output/document.md" --json
```

The default backend is pdfplumber. It extracts text with coordinates, removes detected table regions from ordinary text, and orders text and tables by their vertical position. Line breaks within cells become `<br>`, and Markdown characters are escaped. Font properties provide approximate heading detection. Short text is retained.

This mode suits digital PDFs with a simple reading order and bordered tables. It does not perform OCR or guarantee correct multicolumn reading order. Tables that are not confidently detected may remain plain text. Merged-cell text is repeated only where the detected PDF cell covers another grid position. Genuine empty cells remain empty. Two-level headers with visible column groups and labels spanning both rows are flattened into names such as `Content / Tuition`.

Table parts stay on their source pages. A headerless numbered table repeats the previous page's header when the column boundaries match, the row numbers continue, and no new heading appears above the table. When those checks fail or the previous page is outside the selected range, numeric rows are kept under generic column names. Use Docling for more complex layouts and review the result against the original.

## English sections of bilingual documents

```powershell
python scripts/pdf_to_md.py "admission.pdf" -o "output/admission_en.md" --pages 5-8 --json
```

Page numbers start at 1, and both boundaries are inclusive. Select a single page or one continuous range. In the reviewed BIT admission booklet, English information is on pages 5-8; selecting these pages excludes information unique to the Chinese section.

The script preserves the contents of the selected pages. It does not translate text or automatically decide which Chinese fields to remove from a mixed-language table. `--lang en` selects the OCR language, not a language filter. For an English-only corpus, select the appropriate pages or review mixed-language tables after conversion.

## Scans and complex layouts

```powershell
python -m pip install -r requirements-pdf-ocr.txt
python scripts/pdf_to_md.py "scan.pdf" -o "output/scan.md" --engine docling --ocr force --lang en --json
```

Docling uses layout and table recognition models. RapidOCR runs through ONNX Runtime by default and accepts one language code per conversion. The default language is English. The first run may download models. Inference runs locally.

To select EasyOCR explicitly, install it with `python -m pip install "easyocr>=1.7,<2"` and add `--ocr-engine easyocr`. EasyOCR accepts multiple compatible language codes in one run.

Docling OCR modes:

- `--ocr auto`: standard hybrid processing using the text layer and OCR where the engine applies it.
- `--ocr force`: full-page OCR of the selected pages, suitable for scans or a broken text layer.
- `--ocr off`: disable OCR while retaining layout recognition from available PDF content.

If the lightweight backend detects a page that appears to be scanned, it exits before writing output and suggests Docling. An empty page alone is not an error. Scan detection is heuristic; documents with partially usable text layers require review.

Incomplete Docling conversions are rejected rather than saved as successful output. With `--json`, the script also saves Docling's structured document, including available page and layout information. The JSON identifies the OCR engine when OCR is enabled. Images are not exported. OCR can still extract text from scanned pages.

## Known conversion limitations

- **Borderless multi-column price panels.** Colored backgrounds and visual column
  alignment do not necessarily produce a detected table. The undergraduate
  admission book's accommodation panel can become interleaved text, while its
  label and campus headings become separate blocks. Review campus, room type,
  price and period together in the original PDF; this layout is not yet repaired.
- **Heading and condition boundaries.** Bold sentence endings and tightly wrapped
  continuations remain body text instead of becoming separate headings. This
  preserves clauses such as an eligibility condition continued on the next line.
  Heading detection is still heuristic: review page/column boundaries, short
  labels and conditions split across pages. The indexer keeps short text blocks
  and may group adjacent short sections with shared heading terms within one file.
- **Text layers and reading order.** `pdfplumber` can interleave columns, join adjacent words, or extract hidden text outside the visible page. In the BIT General Admission Book, text from a neighboring page mixed with the scholarship section. Compare multi-column pages against the PDF and review the extracted reading order.
- **Tables without a complete grid.** `pdfplumber` returned the BIT Mechanical Engineering curriculum tables as plain text. Docling with `--ocr off` identified six tables in the same pages. Review the row and column assignments when using either mode for a complex layout.
- **Tables continued across pages.** Docling treated the first data row as the header on two continuation pages of the BIT English-Taught Course Catalogue. The `pdfplumber` continuation rule restored both headers in that catalogue. Check the first data row and its header when a table continues onto another page.
- **OCR accuracy and table columns.** RapidOCR missed the fall application period in the BIT Pre-University Admission Book and distorted an age condition in the English section of the Chinese Language Admission Book. The exchange admission fee table gained an extra column even though the fee values were readable. Check dates, amounts, threshold symbols, and the association between each value and its row or column.
- **Figures and form layout.** The Markdown carries readable text and recognized tables. Refer to the original PDF for screenshots, diagrams, QR codes, and interactive form fields.

Review the original before indexing admission requirements, especially dates, amounts, percentages, negations, required documents, and notes attached to tables. The Markdown files in `data/bit/` include English-section selection and manual corrections. A fresh conversion produces a draft for review.

## A shared notice at the beginning

```powershell
python scripts/pdf_to_md.py "courses.pdf" -o "output/courses.md" --global-notice "Please NOTE: Courses may CHANGE based on the school's arrangements; please refer to the ACTUAL course offerings." --json
```

The supplied notice appears under General notice at the beginning of the Markdown. Exact repetitions in extracted text are removed after whitespace and formatting normalization. Different qualifications, such as a restriction for a specific semester, remain in place. The script does not infer or summarize notices. Ordinary table-cell content is retained. A trailing merged row explicitly labeled as a note is exported as a paragraph and can be promoted like other notices.

For RAG, pass the shared notice along with each relevant retrieved fragment. The current database.py does not do this automatically; placing a notice at the beginning alone does not guarantee its inclusion in an answer.

## Output files

- Markdown contains extracted text and tables. Empty table fields stay empty: the script does not guess Yes/No values, merged-cell values, or translations.
- Optional JSON includes the source path, selected pages, backend and version, OCR mode, and table count. For pdfplumber, it also contains blocks with page numbers and coordinates; for Docling, it contains the structured document. Blocks describe extraction before promotion of the shared notice.
- Without `-o`, Markdown is written next to the PDF. When the source directory is read-only, supply another output path with `-o`.
- Existing output files are protected against accidental replacement. Add `--overwrite` for intentional replacement.

Library documentation: [pdfplumber](https://github.com/jsvine/pdfplumber), [Docling OCR](https://docling-project.github.io/docling/concepts/OCR/), [Docling Python API](https://docling-project.github.io/docling/reference/document_converter/).
