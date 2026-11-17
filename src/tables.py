"""Table-aware retrieval ("table RAG").

A Markdown table embedded as one block of pipes and numbers is hard to find:
the embedding of "| Liangxiang campus | 4 people shared room | CNY 500 |"
says little about "how much is a dorm?". So every table is indexed twice:

* the **table chunk**: the whole table with its section heading and its
  caption (the short line just above it, such as "Accommodation fee (payable
  once per semester upon registration):"), so the model sees the full context;
* one **row chunk** per row, written as a sentence that names every column:
  "Accommodation (Estimated Costs). Campus: Liangxiang campus; Room type:
  4 people shared room; Price per month: CNY 500." Rows are short and
  specific, so the search and the reranker match them well.

When a row is selected, the model gets its whole table instead ("small to big"):
``expand`` replaces the row by the parent table (or, for very long tables
such as the course catalogue, by the header and the matching rows), and
merges several rows of the same table into one passage.
"""
from __future__ import annotations

import hashlib
import re

MAX_TABLE_CHARS = 2500   # longer tables are cut down to the matching rows
MAX_ROWS_PER_TABLE = 400

_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [re.sub(r"\s+", " ", c.replace("<br>", ", ").replace("<br/>", ", ")).strip() for c in line.split("|")]


def parse(text: str) -> dict | None:
    """Header, rows and the original lines of the first Markdown table in ``text``."""
    lines = [l for l in (text or "").splitlines() if l.strip().startswith("|")]
    if len(lines) < 2:
        return None
    header_line, body = lines[0], lines[1:]
    if body and _SEPARATOR.match(body[0].strip()):
        body = body[1:]
    header = _cells(header_line)
    header = [h or ("Type" if i == 0 else f"Column {i + 1}") for i, h in enumerate(header)]
    rows = []
    for line in body:
        if _SEPARATOR.match(line.strip()):
            continue
        cells = _cells(line)
        if not any(cells):
            continue
        cells = (cells + [""] * len(header))[: len(header)]
        rows.append((cells, line.strip()))
    return {"header": header, "header_line": header_line.strip(), "rows": rows}


def table_id(source: str, heading: str, text: str) -> str:
    return hashlib.sha1(f"{source}|{heading}|{text}".encode("utf-8")).hexdigest()[:12]


def is_caption(text: str) -> bool:
    """A short line introducing the next table ("Accommodation fee (...):")."""
    text = (text or "").strip()
    return 0 < len(text) <= 200 and text.endswith(":") and "\n" not in text.strip()


def row_sentence(heading: str, caption: str, header: list[str], cells: list[str]) -> str:
    title = (caption or "").rstrip(":").strip()
    where = heading.split(" > ")[-1] if heading else ""
    label = f"{title} ({where})" if title and where and where.lower() not in title.lower() else (title or where)
    pairs = "; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c)
    return f"{label}. {pairs}." if label else f"{pairs}."


def row_documents(make, table_text: str, metadata: dict, caption: str = "") -> list:
    """One passage per table row. ``make(page_content, metadata)`` builds a document."""
    parsed = parse(table_text)
    if not parsed or len(parsed["rows"]) < 2:
        return []
    heading = metadata.get("heading", "")
    out = []
    for index, (cells, raw) in enumerate(parsed["rows"][:MAX_ROWS_PER_TABLE]):
        sentence = row_sentence(heading, caption, parsed["header"], cells)
        mini = "\n".join([parsed["header_line"], "|" + "---|" * len(parsed["header"]), raw])
        meta = {**metadata, "type": "table_row", "row_index": index}
        out.append(make(f"Section: {heading}\nTable row: {sentence}\n{mini}", meta))
    return out


def _mini_table(full_text: str, row_indexes: list[int]) -> str:
    """Caption, header and only the given rows of a long table."""
    parsed = parse(full_text)
    if not parsed:
        return full_text[:MAX_TABLE_CHARS]
    intro = [l for l in full_text.splitlines() if l.strip() and not l.strip().startswith("|")]
    rows = [parsed["rows"][i][1] for i in sorted(set(row_indexes)) if 0 <= i < len(parsed["rows"])]
    lines = intro + [parsed["header_line"], "|" + "---|" * len(parsed["header"])] + rows
    lines.append(f"(Only {len(rows)} of the {len(parsed['rows'])} rows of this table are shown.)")
    return "\n".join(lines)


def expand(pairs: list[tuple], max_chars: int = MAX_TABLE_CHARS) -> list[tuple]:
    """Replace selected table rows by their table; merge rows of the same table.

    ``pairs`` is [(doc, score)]. A row's metadata holds ``table_id`` and the
    full ``table`` text. The result keeps the order of first appearance and
    the best score of each group.
    """
    groups: dict[str, dict] = {}
    order: list = []
    for doc, score in pairs:
        meta = doc.metadata or {}
        tid = meta.get("table_id")
        if meta.get("type") in ("table_row", "table") and tid:
            group = groups.get(tid)
            if group is None:
                group = groups[tid] = {"rows": [], "table_doc": None, "first": doc, "score": score}
                order.append(("table", tid))
            if meta.get("type") == "table":
                group["table_doc"] = doc
            else:
                group["rows"].append(meta.get("row_index", -1))
            if score is not None and (group["score"] is None or score > group["score"]):
                group["score"] = score
        else:
            order.append(("doc", (doc, score)))
    out = []
    for kind, item in order:
        if kind == "doc":
            out.append(item)
            continue
        group = groups[item]
        if group["table_doc"] is not None:
            out.append((group["table_doc"], group["score"]))
            continue
        first = group["first"]
        meta = dict(first.metadata or {})
        full = meta.get("table") or first.page_content
        text = full if len(full) <= max_chars else _mini_table(full, group["rows"])
        meta.update({"type": "table", "expanded_rows": len(group["rows"])})
        meta.pop("table", None)
        out.append((first.model_copy(update={"page_content": text, "metadata": meta}), group["score"]))
    return out
