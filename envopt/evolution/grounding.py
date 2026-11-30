"""Local corpus grounding: relevant passages and seeded exploration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re


class Corpus:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.documents = []
        with self.path.open() as stream:
            for index, line in enumerate(stream):
                if not line.strip():
                    continue
                row = json.loads(line)
                text = row.get("text") or row.get("orig_doc")
                if isinstance(text, str) and text.strip():
                    self.documents.append({"id": f"corpus:{self.sha256[:16]}:{index}", "text": text,
                                           "metadata": row.get("metadata", {}), "line": index})
        if not self.documents:
            raise ValueError("Grounding corpus has no text documents")

    def select(self, query: str, *, seed: int, count=2, passage_chars=12000) -> list[dict]:
        if count < 1 or passage_chars < 1:
            raise ValueError("Invalid grounding budget")
        words = set(re.findall(r"[a-z][a-z0-9_]{3,}", query.lower()))
        rng = random.Random(seed)
        ranked = []
        for document in self.documents:
            lower = document["text"].lower()
            hits = [word for word in words if word in lower]
            ranked.append((len(hits), rng.random(), document, hits))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        candidates = [item for item in ranked if item[0] > 0][:max(count, count * 4)]
        chosen = [(item, "relevant_candidate") for item in rng.sample(candidates, min(count, len(candidates)))]
        result = []
        for (score, _, document, hits), selection in chosen:
            text = document["text"]
            center = min((text.lower().find(word) for word in hits), default=0)
            start = max(0, center - passage_chars // 4)
            result.append({**document, "text": text[start:start + passage_chars], "start": start,
                           "end": min(len(text), start + passage_chars), "full_chars": len(text),
                           "matching_terms": sorted(hits), "corpus_sha256": self.sha256,
                           "selection": selection if score or selection == "exploration" else "unmatched"})
        return result
