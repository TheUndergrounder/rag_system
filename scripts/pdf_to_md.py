"""Convert a local PDF's text and tables to Markdown.

The default pdfplumber backend needs no models. Use --engine docling for RapidOCR
and model-based layout/table recognition. See README_pdf_to_md.md for examples.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import html
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any


class ConversionError(RuntimeError):
    """An input could not be converted completely."""


@dataclass
class Extraction:
    markdown: str
    metadata: dict[str, Any]


@dataclass
class TableRegion:
    bbox: tuple[float, ...]
    rows: list[list[str | None]]
    column_edges: tuple[float, ...]


def parse_pages(value: str) -> tuple[int, int]:
    """Parse an inclusive, one-based page or page range."""
    match = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", value)
    if match:
        start = int(match[1])
        end = int(match[2] or match[1])
        if 1 <= start <= end:
            return start, end
    raise argparse.ArgumentTypeError("Pages must be a positive page or range, e.g. 5-8")


def markdown_cell(value: str | None) -> str:
    """Keep line breaks and escape characters that would break a table."""
    text = html.escape((value or "").strip(), quote=False)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    text = text.replace("`", "\\`").replace("*", "\\*").replace("_", "\\_")
    return "<br>".join(part.strip() for part in text.splitlines())


def render_table(rows: list[list[str | None]], *, header: list[str | None] | None = None) -> str:
    """Render a rectangular table and repeat a confirmed continuation header."""
    if header is not None:
        rows = [header, *rows]
    rows = [list(row) for row in rows if any((cell or "").strip() for cell in row)]
    if not rows:
        return ""
    width = max(map(len, rows))
    rows = [row + [None] * (width - len(row)) for row in rows]
    # Layout tables can have entire empty columns; they carry no extracted text.
    columns = [i for i in range(width) if any((row[i] or "").strip() for row in rows)]
    rows = [[row[i] for i in columns] for row in rows]
    notes = []
    # Some PDFs draw a note as the final merged row of the table. Keep it as
    # a paragraph so that it is not mistaken for a course or hidden in a cell.
    while len(rows) > 1:
        values = [value.strip() for value in rows[-1] if value and value.strip()]
        if len(values) != 1 or not re.match(r"^\*?\s*(?:please\s+note|note|remark|warning)\b", values[0], re.I):
            break
        notes.insert(0, values[0])
        rows.pop()
    title = ""
    if len(rows) > 1 and sum(bool((v or "").strip()) for v in rows[0]) == 1:
        title = "### " + next(v.strip() for v in rows.pop(0) if v and v.strip()) + "\n\n"
    # A table continued on the next page can start directly with a data row.
    # Use neutral column names rather than turning its first data row into a header.
    if re.fullmatch(r"\d+(?:\.\d+)?", (rows[0][0] or "").strip()):
        header = [f"Column {i + 1}" for i in range(len(rows[0]))]
    else:
        header = rows.pop(0)

    def line(row: list[str | None]) -> str:
        return "| " + " | ".join(markdown_cell(cell) for cell in row) + " |"

    markdown = title + "\n".join([line(header), line(["---"] * len(header)), *(line(r) for r in rows)])
    return markdown + ("\n\n" + "\n\n".join(notes) if notes else "")


def expand_merged_cells(table: Any, rows: list[list[str | None]],
                        column_edges: tuple[float, ...]) -> list[list[str | None]]:
    """Copy cell text into grid positions covered by its PDF rectangle."""
    result = [row.copy() for row in rows]
    row_edges = [row.bbox[1] for row in table.rows] + [table.bbox[3]]
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            value = rows[row_index][column_index]
            if cell is None or not value or not value.strip():
                continue
            left, _, right, bottom = cell
            # Preserve full-width captions and notes as single text blocks.
            if left == column_edges[0] and right == column_edges[-1]:
                continue
            for target_row in range(row_index, len(rows)):
                if row_edges[target_row + 1] > bottom:
                    break
                for target_column in range(column_index, len(column_edges) - 1):
                    if column_edges[target_column + 1] > right:
                        break
                    if result[target_row][target_column] is None:
                        result[target_row][target_column] = value

    # Flatten a two-level header when grouped columns have named subcolumns
    # and the remaining labels visibly span both header rows.
    first = 1 if len(rows) > 1 and sum(bool(v and v.strip()) for v in rows[0]) == 1 else 0
    if first + 2 < len(rows):
        header_cells = table.rows[first].cells
        groups = [cell for i, cell in enumerate(header_cells) if cell and cell[2] > column_edges[i + 1]]
        labels = [cell for cell in header_cells if cell and cell not in groups]
        groups_end_on_first_row = all(cell[3] == row_edges[first + 1] for cell in groups)
        labels_span_both_rows = all(cell[3] == row_edges[first + 2] for cell in labels)
        parent, child = result[first:first + 2]
        if (groups and labels and groups_end_on_first_row and labels_span_both_rows
                and all(v and v.strip() for v in [*parent, *child])):
            result[first:first + 2] = [[
                f"{group} / {label}" if group and group != label else label
                for group, label in zip(parent, child)
            ]]
    return result


def table_regions(table: Any) -> list[TableRegion]:
    """Reject one-cell page layouts, retaining embedded runs of table rows."""
    rows = table.extract()
    if not rows:
        return []
    column_edges = tuple(column.bbox[0] for column in table.columns) + (table.bbox[2],)
    multiple = [sum(bool((cell or "").strip()) for cell in row) >= 2 for row in rows]
    if sum(multiple) >= 2 and sum(multiple) / len(rows) >= 0.4:
        return [TableRegion(table.bbox, expand_merged_cells(table, rows, column_edges), column_edges)]
    # Some PDFs draw the whole page as a layout table. Recover real tables
    # inside it, while leaving the surrounding paragraphs to text extraction.
    result = []
    start = 0
    while start < len(rows):
        if not multiple[start]:
            start += 1
            continue
        end = start + 1
        while end < len(rows) and multiple[end]:
            end += 1
        if end - start >= 2:
            first, last = table.rows[start].bbox, table.rows[end - 1].bbox
            box = (table.bbox[0], first[1], table.bbox[2], last[3])
            result.append(TableRegion(box, rows[start:end], column_edges))
        start = end
    return result


def table_header(rows: list[list[str | None]]) -> list[str | None] | None:
    first = rows[0]
    if len(rows) > 1 and sum(bool(v and v.strip()) for v in first) == 1:
        first = rows[1]
    label = (first[0] or "").strip()
    return first if label and not re.fullmatch(r"\d+(?:\.\d+)?", label) else None


def continues_table(previous: TableRegion, current: TableRegion) -> bool:
    """Recognize an adjacent table by matching columns and consecutive row numbers."""
    left = (previous.rows[-1][0] or "").strip()
    right = (current.rows[0][0] or "").strip()
    return (
        left.isdecimal() and right.isdecimal() and int(left) + 1 == int(right)
        and len(previous.column_edges) == len(current.column_edges)
        and all(abs(a - b) <= 2 for a, b in zip(previous.column_edges, current.column_edges))
    )


def extract_pdfplumber(pdf: Any, pages: tuple[int, int]) -> Extraction:
    output = []
    blocks = []
    table_count = 0
    previous_table = None
    previous_header = None
    for page_number in range(pages[0], pages[1] + 1):
        page = pdf.pages[page_number - 1].dedupe_chars()
        # Refuse an incomplete extraction instead of silently losing scanned pages.
        has_large_image = any(
            image["width"] * image["height"] > page.width * page.height * 0.5
            for image in page.images
        )
        readable_chars = [c for c in page.chars if c.get("text", "").strip()]
        if (not readable_chars and page.images) or (len(readable_chars) < 20 and has_large_image):
            raise ConversionError(
                f"Page {page_number} appears to be scanned. "
                "Use --engine docling --ocr force; no output was saved."
            )

        regions = sorted(
            (region for table in page.find_tables() for region in table_regions(table)),
            key=lambda region: (region.bbox[1], region.bbox[0]),
        )
        boxes = [region.bbox for region in regions]

        def outside_tables(obj: dict[str, Any]) -> bool:
            if obj.get("object_type") != "char":
                return True
            x = (obj["x0"] + obj["x1"]) / 2
            y = (obj["top"] + obj["bottom"]) / 2
            return not any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes)

        lines = page.filter(outside_tables).extract_text_lines()
        body_size = statistics.median([c["size"] for c in readable_chars]) if readable_chars else 10
        events = []
        previous_line = None
        for line in lines:
            text = line["text"].strip()
            if not text:
                continue
            chars = [c for c in line.get("chars", []) if c.get("text", "").strip()]
            bold = chars and all("bold" in c.get("fontname", "").lower() for c in chars)
            large = chars and statistics.median(c["size"] for c in chars) >= body_size * 1.3
            heading = len(text) < 150 and (bold or large) and not re.match(r"^\d+[.)]\s", text)
            # A bold sentence ending is body content, including wrapped eligibility conditions.
            sentence_end = bool(re.search(r"[.!?;。！？；]$", text))
            continuation = False
            if previous_line is not None and not previous_line["heading"]:
                previous = previous_line["line"]
                same_color = {repr(c.get("non_stroking_color")) for c in chars} == previous_line["colors"]
                continuation = (same_color and not large
                                and not re.search(r"[.!?:;。！？：；]$", previous["text"].strip())
                                and 0 <= line["top"] - previous["bottom"] <= body_size * 0.8
                                and abs(line["x0"] - previous["x0"]) <= body_size * 2)
            heading = heading and not sentence_end and not continuation
            previous_line = {"line": line, "heading": heading,
                             "colors": {repr(c.get("non_stroking_color")) for c in chars}}
            if heading:
                text = "## " + text
            # A literal pipe at the start of a paragraph must not become a table
            # when this Markdown is later read by src/parser.py.
            elif text.startswith("|"):
                text = "\\" + text
            events.append((line["top"], line["x0"], "text", text, line))
        inherited_header = None
        if previous_table is not None and previous_header is not None and regions:
            first = regions[0]
            has_new_heading = any(top < first.bbox[1] and content.startswith("## ")
                                  for top, _, _, content, _ in events)
            if not has_new_heading and continues_table(previous_table, first):
                inherited_header = previous_header
        for index, region in enumerate(regions):
            box = region.bbox
            header = inherited_header if index == 0 else None
            events.append((box[1], box[0], "table", render_table(region.rows, header=header), box))
        previous_table = regions[-1] if regions else None
        previous_header = table_header(previous_table.rows) if previous_table is not None else None
        if len(regions) == 1 and inherited_header is not None:
            previous_header = inherited_header
        events.sort(key=lambda event: (event[0], event[1]))

        paragraph = []

        def flush() -> None:
            if paragraph:
                output.append("\n".join(paragraph))
                paragraph.clear()

        previous_bottom = None
        for top, x0, kind, content, location in events:
            if kind == "table" or content.startswith("## "):
                flush()
                output.append(content)
            else:
                if previous_bottom is not None and top - previous_bottom > body_size * 0.8:
                    flush()
                paragraph.append(content)
            if kind == "table":
                table_count += 1
                previous_bottom = location[3]
                bbox = list(location)
            else:
                previous_bottom = location["bottom"]
                bbox = [location["x0"], location["top"], location["x1"], location["bottom"]]
            blocks.append({"type": kind, "page": page_number, "bbox": bbox, "content": content})
        flush()
    return Extraction("\n\n".join(output), {"tables": table_count, "blocks": blocks})


def extract_docling(source: Path, pages: tuple[int, int], ocr: str, languages: list[str],
                    save_json: bool, *, ocr_engine: str = "rapidocr") -> Extraction:
    try:
        from docling.datamodel.base_models import ConversionStatus, InputFormat
        from docling.datamodel import pipeline_options as options
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise ConversionError(
            "Docling is not installed. Run: python -m pip install -r requirements-pdf-ocr.txt"
        ) from exc

    pipeline = options.PdfPipelineOptions()
    pipeline.do_table_structure = True
    pipeline.table_structure_options.do_cell_matching = True
    pipeline.do_ocr = ocr != "off"
    if pipeline.do_ocr:
        # OCR language selects the recognizer; it does not translate or filter text.
        if ocr_engine == "easyocr":
            ocr_options = options.EasyOcrOptions(lang=languages)
        else:
            ocr_options = options.RapidOcrOptions(lang=languages, backend="onnxruntime")
        if ocr == "force":
            if hasattr(options, "OcrMode"):
                ocr_options.mode = options.OcrMode.FULL_PAGE
            else:
                ocr_options.force_full_page_ocr = True
        pipeline.ocr_options = ocr_options
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)},
    )
    result = converter.convert(source, page_range=pages, raises_on_error=True)
    if result.status != ConversionStatus.SUCCESS:
        raise ConversionError(f"Docling conversion is incomplete: {result.status}; {result.errors}")
    document = result.document
    markdown = document.export_to_markdown(image_placeholder="")
    metadata = {"tables": len(document.tables)}
    if pipeline.do_ocr:
        metadata["ocr_engine"] = ocr_engine
    if save_json:
        metadata["document"] = document.export_to_dict()
    return Extraction(markdown, metadata)


def promote_notice(markdown: str, notice: str) -> tuple[str, int]:
    """Move exact repetitions of a supplied notice to the document's beginning.

    Different notices, such as a restriction for a particular semester, stay put.
    No notice is inferred, translated, or summarized automatically.
    """
    def normalized(text: str) -> str:
        text = re.sub(r"[*_`>]", "", text)
        return " ".join(text.split()).casefold()

    target = normalized(notice)
    remaining = []
    removed = 0
    for paragraph in re.split(r"\n\s*\n", markdown):
        if normalized(paragraph) == target:
            removed += 1
            continue
        lines = []
        for line in paragraph.splitlines():
            if not line.lstrip().startswith("|") and normalized(line) == target:
                removed += 1
            else:
                lines.append(line)
        if any(line.strip() for line in lines):
            remaining.append("\n".join(lines))
    return "## General notice\n\n" + notice.strip() + "\n\n" + "\n\n".join(remaining), removed


def convert_pdf(source: Path, *, engine: str = "pdfplumber", pages: tuple[int, int] | None = None,
                ocr: str = "auto", languages: list[str] | None = None, ocr_engine: str = "rapidocr",
                global_notice: str | None = None, save_json: bool = False) -> Extraction:
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".pdf":
        raise ConversionError(f"Input must be an existing PDF file: {source}")
    if engine not in {"pdfplumber", "docling"}:
        raise ConversionError(f"Unknown engine: {engine}")
    if ocr not in {"auto", "off", "force"}:
        raise ConversionError(f"Unknown OCR mode: {ocr}")
    if engine == "pdfplumber" and ocr == "force":
        raise ConversionError("Forced OCR requires --engine docling")
    if ocr_engine not in {"rapidocr", "easyocr"}:
        raise ConversionError(f"Unknown OCR engine: {ocr_engine}")
    if (engine == "docling" and ocr != "off" and ocr_engine == "rapidocr"
            and languages and len(languages) > 1):
        raise ConversionError(
            "RapidOCR accepts one language per conversion. Use --ocr-engine easyocr for multiple languages."
        )
    try:
        import pdfplumber
    except ImportError as exc:
        raise ConversionError("Run: python -m pip install -r requirements-pdf.txt") from exc
    with pdfplumber.open(source) as pdf:
        pages = pages or (1, len(pdf.pages))
        if not (1 <= pages[0] <= pages[1] <= len(pdf.pages)):
            raise ConversionError(f"Page range {pages} is outside this {len(pdf.pages)}-page PDF")
        if engine == "pdfplumber":
            result = extract_pdfplumber(pdf, pages)
        else:
            result = extract_docling(source, pages, ocr, languages or ["en"], save_json, ocr_engine=ocr_engine)
    if not result.markdown.strip():
        raise ConversionError("No text or tables were extracted; no output was saved")
    if global_notice:
        result.markdown, removed = promote_notice(result.markdown, global_notice)
        result.metadata.update(global_notice=global_notice, repeated_notices_removed=removed)
    result.markdown = result.markdown.strip() + "\n"
    result.metadata.update(
        source_file=str(source), source_pages=list(range(pages[0], pages[1] + 1)),
        engine=engine, engine_version=importlib.metadata.version(engine),
        ocr=ocr if engine == "docling" else "off", ocr_languages=languages or ["en"],
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local PDF file")
    parser.add_argument("-o", "--output", type=Path, help="Output .md path (default: next to PDF)")
    parser.add_argument("--engine", choices=["pdfplumber", "docling"], default="pdfplumber")
    parser.add_argument("--pages", type=parse_pages, help="Inclusive pages, e.g. 5-8 or 7")
    parser.add_argument("--ocr", choices=["auto", "off", "force"], default="auto", help="Docling OCR mode")
    parser.add_argument("--ocr-engine", choices=["rapidocr", "easyocr"], default="rapidocr",
                        help="Docling OCR engine (default: rapidocr)")
    parser.add_argument("--lang", nargs="+", default=["en"], help="OCR language codes (default: en)")
    parser.add_argument("--global-notice", help="Put this notice at the top; remove exact repetitions")
    parser.add_argument("--json", action="store_true", help="Also save provenance and structured content as .json")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing output files")
    args = parser.parse_args(argv)
    try:
        output = (args.output or args.input.with_suffix(".md")).expanduser().resolve()
        if output.suffix.lower() != ".md":
            raise ConversionError("Output filename must end with .md")
        targets = [output] + ([output.with_suffix(".json")] if args.json else [])
        if not args.overwrite:
            for target in targets:
                if target.exists():
                    raise ConversionError(f"Output exists: {target}. Choose another name or use --overwrite")
        result = convert_pdf(args.input, engine=args.engine, pages=args.pages, ocr=args.ocr,
                             languages=args.lang, ocr_engine=args.ocr_engine,
                             global_notice=args.global_notice, save_json=args.json)
        payloads = [(output, result.markdown)]
        if args.json:
            payloads.append((targets[1], json.dumps(result.metadata, ensure_ascii=False, indent=2) + "\n"))
        for target, content in payloads:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w" if args.overwrite else "x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
        print(f"Saved {output}: {len(result.metadata['source_pages'])} pages, {result.metadata['tables']} tables")
        if args.json:
            print(f"Saved {targets[1]}")
        return 0
    except Exception as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
