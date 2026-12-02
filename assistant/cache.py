"""
Hybrid answer cache.

Looks up a new question against previously answered ones in three layers,
cheapest first, and stops at the first confident match:

  1. Exact     normalized text is identical            → 0 tokens
  2. Lexical   same words, different order/phrasing    → 0 tokens
  3. Semantic  same meaning, different words           → embedding only, no chat tokens

The embedding computed for layer 3 is reused for retrieval on a miss,
so a cache miss costs nothing extra.

Guards against wrong hits:
  - Entries are scoped by category filter, chat model and data version,
    so changing the ticket data or model never serves stale answers.
  - "Identifier guard": if the questions mention different numbers or
    codes (502 vs 504, TICK-003 vs TICK-008), it is never a hit, no matter
    how similar the rest of the text is.
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "i", "we", "you", "our", "my", "me", "us", "it", "its", "this", "that", "these",
    "to", "of", "in", "on", "for", "with", "at", "by", "from", "and", "or", "but",
    "how", "what", "why", "when", "which", "who", "can", "could", "should", "would",
    "please", "any", "there", "have", "has", "had", "get", "getting", "keep", "keeps",
}

_ID_PATTERN = re.compile(r"[\w-]*\d[\w-]*")  # tokens containing a digit: 502, tick-003, 1205, v2


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_tokens(text: str) -> list[str]:
    return [_stem(w) for w in normalize(text).split() if w not in STOPWORDS]


def identifiers(text: str) -> frozenset[str]:
    return frozenset(_ID_PATTERN.findall(normalize(text)))


def lexical_similarity(a: str, b: str) -> float:
    """Max of token-set Jaccard and sequence similarity on sorted content words."""
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    jaccard = len(sa & sb) / len(sa | sb)
    seq = difflib.SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    return max(jaccard, seq)


@dataclass
class CacheHit:
    layer: str              # "exact" | "lexical" | "semantic"
    score: float
    matched_question: str
    answer: str
    sources: list[dict]
    tokens_saved: int
    entry_id: int


@dataclass
class _Entry:
    id: int
    question: str
    norm: str
    ids: frozenset[str]
    embedding: np.ndarray | None
    answer: str
    sources: list[dict]
    tokens: int
    created_at: float


@dataclass
class CacheStats:
    entries: int = 0
    lookups: int = 0
    hits: dict = field(default_factory=lambda: {"exact": 0, "lexical": 0, "semantic": 0})
    tokens_saved: int = 0

    @property
    def total_hits(self) -> int:
        return sum(self.hits.values())

    @property
    def hit_rate(self) -> float:
        return self.total_hits / self.lookups if self.lookups else 0.0


class HybridCache:
    def __init__(
        self,
        db_path: Path,
        scope: str,
        lexical_threshold: float = 0.85,
        semantic_threshold: float = 0.92,
        ttl_days: float | None = 30,
    ):
        """
        scope: a string such as "<chat model>|<data version>". Entries written
               under a different scope are ignored (and pruned).
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.scope = scope
        self.lexical_threshold = lexical_threshold
        self.semantic_threshold = semantic_threshold
        self.ttl_seconds = ttl_days * 86400 if ttl_days else None
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()
        self._prune()

    # ------------------------------------------------------------------ setup
    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS entries (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                scope       TEXT NOT NULL,
                filter_key  TEXT NOT NULL,
                question    TEXT NOT NULL,
                norm        TEXT NOT NULL,
                embedding   BLOB,
                answer      TEXT NOT NULL,
                sources     TEXT NOT NULL,
                tokens      INTEGER NOT NULL DEFAULT 0,
                hits        INTEGER NOT NULL DEFAULT 0,
                created_at  REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_entries_lookup ON entries(scope, filter_key, norm);
            CREATE TABLE IF NOT EXISTS stats (
                scope   TEXT NOT NULL,
                key     TEXT NOT NULL,
                value   INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (scope, key)
            );
            """
        )
        self._conn.commit()

    def _prune(self) -> None:
        self._conn.execute("DELETE FROM entries WHERE scope != ?", (self.scope,))
        self._conn.execute("DELETE FROM stats WHERE scope != ?", (self.scope,))
        if self.ttl_seconds:
            self._conn.execute("DELETE FROM entries WHERE created_at < ?", (time.time() - self.ttl_seconds,))
        self._conn.commit()

    def _bump(self, key: str, amount: int = 1) -> None:
        self._conn.execute(
            "INSERT INTO stats(scope, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(scope, key) DO UPDATE SET value = value + excluded.value",
            (self.scope, key, amount),
        )

    def _entries(self, filter_key: str) -> list[_Entry]:
        rows = self._conn.execute(
            "SELECT id, question, norm, embedding, answer, sources, tokens, created_at "
            "FROM entries WHERE scope = ? AND filter_key = ?",
            (self.scope, filter_key),
        ).fetchall()
        out = []
        for r in rows:
            emb = np.frombuffer(r[3], dtype=np.float32) if r[3] else None
            out.append(_Entry(r[0], r[1], r[2], identifiers(r[1]), emb, r[4], json.loads(r[5]), r[6], r[7]))
        return out

    # ----------------------------------------------------------------- lookup
    def lookup_text(self, question: str, filter_key: str = "all") -> CacheHit | None:
        """Layers 1-2. Costs zero tokens — call this BEFORE embedding the question."""
        norm = normalize(question)
        q_ids = identifiers(question)
        entries = self._entries(filter_key)

        for e in entries:
            if e.norm == norm:
                return self._record_hit(e, "exact", 1.0)

        best, best_score = None, 0.0
        for e in entries:
            if e.ids != q_ids:
                continue
            score = lexical_similarity(question, e.question)
            if score > best_score:
                best, best_score = e, score
        if best and best_score >= self.lexical_threshold:
            return self._record_hit(best, "lexical", best_score)
        return None

    def lookup_semantic(self, question: str, embedding: list[float] | np.ndarray,
                        filter_key: str = "all") -> CacheHit | None:
        """Layer 3. Needs the question's embedding (which retrieval needs anyway)."""
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        q_ids = identifiers(question)

        best, best_score = None, 0.0
        for e in self._entries(filter_key):
            if e.embedding is None or e.ids != q_ids or e.embedding.shape != q.shape:
                continue
            v = e.embedding / (np.linalg.norm(e.embedding) or 1.0)
            score = float(np.dot(q, v))
            if score > best_score:
                best, best_score = e, score
        if best and best_score >= self.semantic_threshold:
            return self._record_hit(best, "semantic", best_score)
        return None

    def record_miss(self) -> None:
        self._bump("lookups")
        self._conn.commit()

    def _record_hit(self, e: _Entry, layer: str, score: float) -> CacheHit:
        self._conn.execute("UPDATE entries SET hits = hits + 1 WHERE id = ?", (e.id,))
        self._bump("lookups")
        self._bump(f"hit_{layer}")
        self._bump("tokens_saved", e.tokens)
        self._conn.commit()
        return CacheHit(layer, score, e.question, e.answer, e.sources, e.tokens, e.id)

    # ------------------------------------------------------------------ write
    def store(self, question: str, answer: str, sources: list[dict], tokens: int,
              embedding: list[float] | np.ndarray | None, filter_key: str = "all") -> None:
        blob = np.asarray(embedding, dtype=np.float32).tobytes() if embedding is not None else None
        self._conn.execute(
            "INSERT INTO entries(scope, filter_key, question, norm, embedding, answer, sources, tokens, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self.scope, filter_key, question, normalize(question), blob, answer,
             json.dumps(sources), int(tokens), time.time()),
        )
        self._conn.commit()

    # ------------------------------------------------------------------ admin
    def stats(self) -> CacheStats:
        s = CacheStats()
        s.entries = self._conn.execute(
            "SELECT COUNT(*) FROM entries WHERE scope = ?", (self.scope,)).fetchone()[0]
        for key, value in self._conn.execute("SELECT key, value FROM stats WHERE scope = ?", (self.scope,)):
            if key == "lookups":
                s.lookups = value
            elif key == "tokens_saved":
                s.tokens_saved = value
            elif key.startswith("hit_"):
                s.hits[key[4:]] = value
        return s

    def recent(self, limit: int = 8) -> list[tuple[str, int]]:
        return self._conn.execute(
            "SELECT question, hits FROM entries WHERE scope = ? ORDER BY created_at DESC LIMIT ?",
            (self.scope, limit),
        ).fetchall()

    def clear(self) -> None:
        self._conn.execute("DELETE FROM entries WHERE scope = ?", (self.scope,))
        self._conn.execute("DELETE FROM stats WHERE scope = ?", (self.scope,))
        self._conn.commit()
