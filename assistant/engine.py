"""
Ticket assistant engine used by the Streamlit app.

Flow for one question:

    question
      │
      ├─► cache: exact / lexical ............ hit → return (0 tokens)
      │
      ├─► embed question (1 small embedding call)
      │
      ├─► cache: semantic ................... hit → return (no chat tokens)
      │
      ├─► hybrid retrieval: BM25 + vector, fused with RRF
      ├─► relevance gate ................... nothing relevant → refuse (no chat tokens)
      ├─► grounded generation with citations
      └─► store answer in cache
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

from assistant.cache import CacheHit, HybridCache
from shared.utils import (
    CHAT_MODEL,
    DATA_PATH,
    EMBEDDING_MODEL,
    REPO_ROOT,
    load_tickets,
    ticket_to_text,
)

APP_DATA = REPO_ROOT / ".appdata"
NO_ANSWER = "The ticket history doesn't cover this. Try rephrasing, or check with the owning team."

SYSTEM_PROMPT = (
    "You are a support troubleshooting assistant. Answer using ONLY the tickets provided.\n"
    "Rules:\n"
    f"1. If the tickets do not contain the answer, reply exactly: \"{NO_ANSWER}\"\n"
    "2. Never invent steps, commands, settings or causes that are not in the tickets.\n"
    "3. Cite ticket IDs in square brackets after each fact, e.g. [TICK-004].\n"
    "4. Start with a one-sentence likely cause, then the fix as short numbered steps.\n"
    "5. If tickets disagree, say so and cite both."
)


@dataclass
class Answer:
    text: str
    sources: list[dict]
    origin: str                      # "generated" | "cache:exact" | "cache:lexical" | "cache:semantic" | "refused"
    chat_tokens: int = 0
    embedding_tokens: int = 0
    seconds: float = 0.0
    cache_score: float | None = None
    matched_question: str | None = None
    tokens_saved: int = 0
    timings: dict = field(default_factory=dict)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _data_version(tickets_path: Path) -> str:
    digest = hashlib.sha256(tickets_path.read_bytes()).hexdigest()[:12]
    return f"{EMBEDDING_MODEL}:{digest}"


class TicketAssistant:
    def __init__(
        self,
        top_k: int = 4,
        min_relevance: float = 0.30,
        lexical_threshold: float = 0.85,
        semantic_threshold: float = 0.92,
    ):
        self.client = OpenAI()
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.tickets = {t["ticket_id"]: t for t in load_tickets()}
        self.version = _data_version(DATA_PATH)

        self._ids = list(self.tickets)
        self._bm25 = BM25Okapi([_tokenize(ticket_to_text(self.tickets[i])) for i in self._ids])
        self._collection = self._load_collection()

        self.cache = HybridCache(
            APP_DATA / "answer_cache.sqlite",
            scope=f"{CHAT_MODEL}|{self.version}",
            lexical_threshold=lexical_threshold,
            semantic_threshold=semantic_threshold,
        )

    # ----------------------------------------------------------- vector store
    def _load_collection(self):
        client = chromadb.PersistentClient(path=str(APP_DATA / "vectorstore"))
        name = "tickets_" + hashlib.md5(self.version.encode()).hexdigest()[:10]
        # Drop collections from older data versions
        for c in client.list_collections():
            cname = c if isinstance(c, str) else c.name
            if cname.startswith("tickets_") and cname != name:
                client.delete_collection(cname)
        col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        if col.count() == 0:
            texts = [ticket_to_text(self.tickets[i]) for i in self._ids]
            vectors = self._embed(texts)[0]
            col.add(
                ids=self._ids,
                embeddings=vectors,
                documents=texts,
                metadatas=[{"category": self.tickets[i]["category"]} for i in self._ids],
            )
        return col

    def _embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        resp = self.client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        tokens = resp.usage.total_tokens if resp.usage else 0
        return [d.embedding for d in resp.data], tokens

    # -------------------------------------------------------------- retrieval
    def _retrieve(self, question: str, q_vec: list[float], category: str | None) -> list[dict]:
        """Hybrid BM25 + vector retrieval, fused with Reciprocal Rank Fusion."""
        k_candidates = min(10, len(self._ids))
        where = {"category": category} if category else None
        res = self._collection.query(query_embeddings=[q_vec], n_results=k_candidates, where=where)
        vec_ids = res["ids"][0]
        vec_sim = {tid: 1 - d for tid, d in zip(vec_ids, res["distances"][0])}

        scores = self._bm25.get_scores(_tokenize(question))
        bm25_ids = [
            self._ids[i]
            for i in sorted(range(len(self._ids)), key=lambda i: scores[i], reverse=True)
            if scores[i] > 0 and (not category or self.tickets[self._ids[i]]["category"] == category)
        ][:k_candidates]

        fused: dict[str, float] = {}
        for rank, tid in enumerate(vec_ids, 1):
            fused[tid] = fused.get(tid, 0) + 1 / (60 + rank)
        for rank, tid in enumerate(bm25_ids, 1):
            fused[tid] = fused.get(tid, 0) + 1 / (60 + rank)

        ranked = sorted(fused, key=fused.get, reverse=True)[: self.top_k]
        hits = []
        for tid in ranked:
            sim = vec_sim.get(tid)
            if sim is None:  # BM25-only hit: score it against the query vector
                got = self._collection.get(ids=[tid], include=["embeddings"])
                emb = got["embeddings"][0]
                sim = sum(a * b for a, b in zip(q_vec, emb))
            hits.append({**self.tickets[tid], "relevance": round(float(sim), 3),
                         "keyword_match": tid in bm25_ids[:self.top_k]})
        return hits

    # ------------------------------------------------------------- generation
    def _generate(self, question: str, hits: list[dict]) -> tuple[str, int]:
        context = "\n\n---\n\n".join(ticket_to_text(h) for h in hits)
        resp = self.client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Tickets:\n{context}\n\nQuestion: {question}"},
            ],
        )
        tokens = resp.usage.total_tokens if resp.usage else 0
        return resp.choices[0].message.content.strip(), tokens

    # ----------------------------------------------------------------- public
    def ask(self, question: str, category: str | None = None, use_cache: bool = True) -> Answer:
        t0 = time.perf_counter()
        filter_key = category or "all"
        timings = {}

        def from_hit(hit: CacheHit, embedding_tokens: int = 0) -> Answer:
            return Answer(
                text=hit.answer, sources=hit.sources, origin=f"cache:{hit.layer}",
                embedding_tokens=embedding_tokens, seconds=time.perf_counter() - t0,
                cache_score=hit.score, matched_question=hit.matched_question,
                tokens_saved=hit.tokens_saved, timings=timings,
            )

        # Layers 1-2: zero tokens
        if use_cache:
            hit = self.cache.lookup_text(question, filter_key)
            timings["cache_text"] = time.perf_counter() - t0
            if hit:
                return from_hit(hit)

        # One embedding call, shared by the semantic cache and retrieval
        t = time.perf_counter()
        (q_vec,), emb_tokens = self._embed([question])
        timings["embed"] = time.perf_counter() - t

        # Layer 3: no chat tokens
        if use_cache:
            hit = self.cache.lookup_semantic(question, q_vec, filter_key)
            if hit:
                return from_hit(hit, emb_tokens)
            self.cache.record_miss()

        t = time.perf_counter()
        hits = self._retrieve(question, q_vec, category)
        timings["retrieve"] = time.perf_counter() - t

        relevant = [h for h in hits if h["relevance"] >= self.min_relevance]
        if not relevant:
            return Answer(NO_ANSWER, [], "refused", embedding_tokens=emb_tokens,
                          seconds=time.perf_counter() - t0, timings=timings)

        t = time.perf_counter()
        text, chat_tokens = self._generate(question, relevant)
        timings["generate"] = time.perf_counter() - t

        sources = [
            {k: h[k] for k in ("ticket_id", "title", "category", "priority", "created_date",
                               "description", "resolution", "relevance", "keyword_match")}
            for h in relevant
        ]
        grounded = NO_ANSWER not in text
        if use_cache and grounded:
            self.cache.store(question, text, sources, chat_tokens + emb_tokens, q_vec, filter_key)

        return Answer(text, sources if grounded else [], "generated" if grounded else "refused",
                      chat_tokens=chat_tokens, embedding_tokens=emb_tokens,
                      seconds=time.perf_counter() - t0, timings=timings)

    @property
    def categories(self) -> list[str]:
        return sorted({t["category"] for t in self.tickets.values()})
