"""Retrieve source passages through an immutable, provenance-bearing JSON graph."""

import json
import math
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from src.source_identity import SourceResolver


_STOP_WORDS = set(
    "a an and are as at be bit by can could do does for from has have how i in is it "
    "me my of on or our please should so that the their these this to university "
    "what when where which who with would you your student students applicant applicants "
    "beijing institute technology undergraduate degree exchange international".split()
)
_WORD_ALIASES = {
    "dorm": "accommodation", "dormitory": "accommodation", "housing": "accommodation",
    "refund": "refundable", "notarized": "certified", "notarization": "certified",
    "certification": "certified", "native": "native", "papers": "documents",
    "classes": "courses", "email": "email", "guardian": "guardian",
}
_GRAPH_NOTICE = (
    "Additional graph facts from this source document, not quotations from the preceding passage. "
    "Relations are positive assertions; "
    "a missing relation does not prove a negative answer. Apply each fact only to its stated "
    "applicant category and source. The original source resolves omitted conditions or conflicts."
)


def _words(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [_WORD_ALIASES.get(word, word) for word in words if word not in _STOP_WORDS]


def _properties(properties):
    return json.dumps(properties, ensure_ascii=False, sort_keys=True)


class GraphRetriever:
    """Link entities, follow two graph hops, and return their original source chunks."""

    def __init__(self, path=None):
        self.path = Path(path or os.getenv(
            "GRAPH_PATH", str(Path(__file__).resolve().parents[1] / "data/graph/graph.json")
        ))
        graph = json.loads(self.path.read_text(encoding="utf-8-sig"))
        self.nodes = {node["id"]: node for node in graph["nodes"]}
        if len(self.nodes) != len(graph["nodes"]):
            raise ValueError("Graph node IDs must be unique")
        self.edges = graph["edges"]
        self.adjacent = defaultdict(list)
        for index, edge in enumerate(self.edges):
            if edge["source"] not in self.nodes or edge["target"] not in self.nodes:
                raise ValueError("Graph edge references a missing node")
            self.adjacent[edge["source"]].append(index)
            self.adjacent[edge["target"]].append(index)
        self.node_text = {
            key: " ".join((node["name"], node["type"], node.get("topic", ""),
                            _properties(node.get("props", {}))))
            for key, node in self.nodes.items()
        }
        self.node_terms = {key: set(_words(text)) for key, text in self.node_text.items()}
        counts = Counter(word for terms in self.node_terms.values() for word in terms)
        self.idf = {word: math.log(1 + len(self.nodes) / count) for word, count in counts.items()}
        self.category_sources = defaultdict(set)
        for node in self.nodes.values():
            if node["type"] == "ApplicantType":
                category = "exchange" if "exchange" in node["name"].lower() else "degree"
                self.category_sources[category].update(node.get("sources", []))
        self.last_trace = {}

    def _excluded_sources(self, query):
        exchange = bool(re.search(r"\bexchange\b", query, re.IGNORECASE))
        degree = bool(re.search(r"\bdegree\b|\bbachelor", query, re.IGNORECASE))
        if exchange and degree:
            return set()
        if exchange and not degree:
            return self.category_sources["degree"] - self.category_sources["exchange"]
        if degree or (not exchange and re.search(r"\bundergraduate\b", query, re.IGNORECASE)):
            return self.category_sources["exchange"] - self.category_sources["degree"]
        return set()

    def _score(self, terms, query_terms):
        return sum(self.idf.get(word, 1.0) for word in query_terms & terms)

    def _link(self, query, query_terms, excluded):
        scores = {}
        normalized = " ".join(_words(query))
        for key, node in self.nodes.items():
            if node["type"] in {"University", "ApplicantType"}:
                continue
            score = self._score(self.node_terms[key], query_terms)
            names = [node["name"]] + node.get("props", {}).get("aliases", [])
            for name in names:
                phrase = " ".join(_words(name))
                if phrase and f" {phrase} " in f" {normalized} ":
                    score += 2 * sum(self.idf.get(word, 1.0) for word in phrase.split())
            supported = any(source not in excluded for source in node.get("sources", []))
            supported = supported or any(self.edges[index].get("source_doc") not in excluded
                                         for index in self.adjacent[key])
            if supported and score > 0:
                scores[key] = score
        return dict(sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:8])

    def _walk(self, seeds, query_terms, excluded):
        reached = dict(seeds)
        selected_edges = {}
        frontier = dict(seeds)
        for hop in range(2):
            following = {}
            for key, origin_score in frontier.items():
                node = self.nodes[key]
                if node["type"] in {"University", "ApplicantType"}:
                    continue
                if hop and len(self.adjacent[key]) > 18:
                    continue
                candidates = []
                for index in self.adjacent[key]:
                    edge = self.edges[index]
                    if edge.get("source_doc") in excluded:
                        continue
                    other = edge["target"] if edge["source"] == key else edge["source"]
                    other_score = self._score(self.node_terms[other], query_terms)
                    score = origin_score * 0.65 + other_score
                    candidates.append((score, index, other))
                for score, index, other in sorted(candidates, reverse=True)[:24]:
                    selected_edges[index] = max(score, selected_edges.get(index, 0))
                    if other not in reached:
                        reached[other] = score
                        following[other] = score
            frontier = following
        return reached, selected_edges

    def retrieve(self, query, k, *, vectordb):
        if k <= 0:
            return []
        query_terms = set(_words(query))
        excluded = self._excluded_sources(query)
        seeds = self._link(query, query_terms, excluded)
        if not seeds:
            self.last_trace = {"seeds": [], "nodes": [], "edges": [], "candidates": []}
            return []
        reached, edges = self._walk(seeds, query_terms, excluded)
        facts = []
        for key, score in reached.items():
            node = self.nodes[key]
            properties = node.get("props", {})
            if not properties:
                continue
            text = f"{node['type']} {node['name']}: {_properties(properties)}"
            for source in node.get("sources", []):
                if source not in excluded:
                    facts.append((score, source, node.get("section", ""), text, [key], []))
        for index, score in edges.items():
            edge = self.edges[index]
            left, right = self.nodes[edge["source"]], self.nodes[edge["target"]]
            text = f"{left['name']} --{edge['relation']}--> {right['name']}"
            if edge.get("props"):
                text += " " + _properties(edge["props"])
            facts.append((score, edge["source_doc"], edge.get("section", ""), text,
                          [edge["source"], edge["target"]], [index]))
        records = vectordb.get(include=["documents", "metadatas"])
        resolver = SourceResolver(source for metadata in records["metadatas"]
                                  for source in metadata.get("source", "").split(" / "))
        resolved_facts = []
        for score, source, section, value, node_ids, edge_ids in facts:
            resolved = resolver.resolve(source)
            if resolved is not None:
                resolved_facts.append((score, resolved, section, resolver.rewrite_downloads(value), node_ids, edge_ids))
        facts = resolved_facts
        excluded = {resolved for source in excluded if (resolved := resolver.resolve(source)) is not None}
        candidates = []
        for chunk_id, text, metadata in zip(records["ids"], records["documents"], records["metadatas"], strict=True):
            sources = set(metadata.get("source", "").split(" / "))
            if sources & excluded:
                continue
            relevant = [fact for fact in facts if fact[1] in sources]
            if not relevant:
                continue
            heading_terms = set(_words(metadata.get("heading", "")))
            body_terms = set(_words(text))
            ranked_facts = []
            for fact in relevant:
                score, source, section, value, node_ids, edge_ids = fact
                section_terms = set(_words(section))
                heading_overlap = len(section_terms & heading_terms) / max(1, len(section_terms))
                fact_overlap = self._score(set(_words(value)), query_terms)
                entity_overlap = max(
                    (len(set(_words(self.nodes[key]["name"])) & body_terms) /
                     max(1, len(set(_words(self.nodes[key]["name"])))))
                    for key in node_ids
                )
                # Synthetic graph section labels are soft evidence, never exact lookup keys.
                adjusted = score + 3 * heading_overlap + fact_overlap + 3 * entity_overlap
                if not edge_ids:
                    adjusted += 4
                provenance = f"[{source} | {section}] {value}"
                # File-level provenance alone does not bind a fact to this passage.
                anchored = heading_overlap >= 0.6 or entity_overlap == 1
                ranked_facts.append((adjusted, provenance, node_ids, edge_ids, anchored))
            ranked_facts.sort(key=lambda fact: (-fact[0], fact[1]))
            chosen, selected_nodes, selected_edges = [], set(), set()
            size = 0
            for score, value, node_ids, edge_ids, anchored in ranked_facts:
                if not anchored or value in chosen or size + len(value) > 600:
                    continue
                chosen.append(value)
                size += len(value)
                selected_nodes.update(node_ids)
                selected_edges.update(edge_ids)
                if len(chosen) == 4:
                    break
            score = ranked_facts[0][0] + 2 * self._score(body_terms, query_terms)
            score += 2 * self._score(heading_terms, query_terms)
            enriched_metadata = dict(metadata)
            enriched_metadata.update(graph_facts=json.dumps(chosen, ensure_ascii=False),
                                     graph_original_text=text,
                                     graph_node_ids=json.dumps(sorted(selected_nodes)),
                                     graph_edge_ids=json.dumps(sorted(selected_edges)),
                                     graph_omitted_fact_count=len(ranked_facts) - len(chosen))
            content = text + "\n\n" + _GRAPH_NOTICE + "\n" + "\n".join(chosen)
            candidates.append((score, Document(id=chunk_id, page_content=content, metadata=enriched_metadata)))
        candidates.sort(key=lambda item: (-item[0], item[1].id))
        selected = [doc for score, doc in candidates[:k]]
        self.last_trace = {"seeds": list(seeds), "nodes": sorted(reached), "edges": sorted(edges),
                           "candidates": [doc.id for doc in selected]}
        return selected


@lru_cache(maxsize=4)
def _retriever(path):
    return GraphRetriever(path)


def retrieve_graph_candidates(query, k, *, vectordb):
    """Retrieve graph-backed source chunks without a dense-search fallback."""
    path = os.getenv("GRAPH_PATH", str(Path(__file__).resolve().parents[1] / "data/graph/graph.json"))
    return _retriever(path).retrieve(query, k, vectordb=vectordb)
