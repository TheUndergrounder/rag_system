"""Resolve format-only source changes without conflating ambiguous documents."""

import re
from collections import defaultdict
from pathlib import PurePosixPath


class SourceResolver:
    def __init__(self, sources):
        self.sources = set(sources)
        self.by_stem = defaultdict(set)
        for source in self.sources:
            path = PurePosixPath(source.replace("\\", "/"))
            if path.suffix.lower() in {".md", ".txt", ".pdf", ".doc", ".docx"}:
                self.by_stem[str(path.with_suffix("")).casefold()].add(source)

    def resolve(self, source):
        if source in self.sources:
            return source
        path = PurePosixPath(source.replace("\\", "/"))
        if path.suffix.lower() not in {".md", ".txt", ".pdf", ".doc", ".docx"}:
            return None
        matches = self.by_stem.get(str(path.with_suffix("")).casefold(), set())
        return next(iter(matches)) if len(matches) == 1 else None

    def rewrite_downloads(self, text):
        """Rewrite only local asset URLs; retain facts and external URLs verbatim."""
        def replace(match):
            original = match[1]
            resolved = self.resolve(original)
            return "/download/" + (resolved or original)
        return re.sub(r"(?<![\w/:])/download/([^\s\"'<>]+\.(?:md|txt|pdf|docx?))\b", replace, text, flags=re.I)
