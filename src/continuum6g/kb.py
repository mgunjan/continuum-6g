"""Offline-first SQLite FTS5 + pluggable vector hybrid knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import sqlite3
from typing import Any, Callable

from continuum6g.corpus import DEFAULT_SPEC_CORPUS, SpecClause

_RRF_K = 60


@dataclass
class SearchHit:
    """Single ranked hit returned by spec, run, or hybrid KB search."""

    kind: str
    item_id: str
    title: str
    score: float
    snippet: str
    metadata: dict[str, Any]


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a syntax-safe SQLite FTS5 query.

    Each whitespace-delimited token containing at least one alphanumeric
    character is quoted as an FTS5 phrase literal so punctuation such as dots,
    hyphens, angle brackets, or FTS5 operator keywords (AND/OR/NOT/NEAR) never
    trigger SQLite FTS5 syntax errors.
    """
    cleaned = query.replace("\x00", " ").replace('"', " ")
    tokens = [tok for tok in cleaned.split() if any(ch.isalnum() for ch in tok)]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )
    if not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _flatten_for_text(value: Any) -> str:
    """Flatten nested JSON-compatible structures into searchable plain text."""
    parts: list[str] = []

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, dict):
            for key, val in node.items():
                parts.append(str(key))
                _walk(val)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)
        else:
            parts.append(str(node))

    _walk(value)
    return " ".join(parts)


def _spec_document_text(clause: SpecClause) -> str:
    """Render a SpecClause into a single text string for embedding."""
    return " ".join(
        [
            clause.clause_id,
            clause.standard,
            clause.title,
            clause.domain,
            clause.summary,
            " ".join(clause.invariants),
            " ".join(clause.keywords),
        ]
    )


def _run_document_text(
    run_id: str,
    intent: str,
    verdict: str,
    failure_class: str,
    summary: str,
    artifacts_text: str,
) -> str:
    """Render a run record into a single text string for embedding."""
    return " ".join(
        [run_id, intent, verdict, failure_class, summary, artifacts_text]
    )


class HybridKnowledgeBase:
    """SQLite FTS5 (BM25) + optional vector embedding knowledge base."""

    def __init__(
        self,
        db_path: str = ":memory:",
        embedder: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._db_path = db_path
        self._embedder = embedder
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS specs (
                    clause_id TEXT PRIMARY KEY,
                    standard TEXT NOT NULL,
                    title TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    invariants_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    embedding_json TEXT
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS specs_fts USING fts5(
                    clause_id,
                    standard,
                    title,
                    domain,
                    summary,
                    invariants,
                    keywords
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    intent TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    failure_class TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    artifacts_json TEXT NOT NULL,
                    chain_sha256 TEXT NOT NULL,
                    embedding_json TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS runs_fts USING fts5(
                    run_id,
                    intent,
                    verdict,
                    failure_class,
                    summary,
                    artifacts_text
                );
                """
            )

    def __enter__(self) -> HybridKnowledgeBase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if not self._closed:
            self._conn.close()
            self._closed = True

    def seed_default_corpus(self) -> int:
        """Seed all curated clauses from DEFAULT_SPEC_CORPUS and return count."""
        for clause in DEFAULT_SPEC_CORPUS:
            self.upsert_spec(clause)
        return len(DEFAULT_SPEC_CORPUS)

    def upsert_spec(self, clause: SpecClause) -> None:
        """Insert or update a specification clause in normalized and FTS5 tables."""
        invariants_json = json.dumps(clause.invariants)
        keywords_json = json.dumps(clause.keywords)
        invariants_text = " ".join(clause.invariants)
        keywords_text = " ".join(clause.keywords)
        embedding_json = (
            json.dumps(self._embedder(_spec_document_text(clause)))
            if self._embedder is not None
            else None
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO specs (
                    clause_id,
                    standard,
                    title,
                    domain,
                    summary,
                    invariants_json,
                    keywords_json,
                    embedding_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(clause_id) DO UPDATE SET
                    standard = excluded.standard,
                    title = excluded.title,
                    domain = excluded.domain,
                    summary = excluded.summary,
                    invariants_json = excluded.invariants_json,
                    keywords_json = excluded.keywords_json,
                    embedding_json = excluded.embedding_json
                """,
                (
                    clause.clause_id,
                    clause.standard,
                    clause.title,
                    clause.domain,
                    clause.summary,
                    invariants_json,
                    keywords_json,
                    embedding_json,
                ),
            )
            self._conn.execute(
                "DELETE FROM specs_fts WHERE clause_id = ?",
                (clause.clause_id,),
            )
            self._conn.execute(
                """
                INSERT INTO specs_fts (
                    clause_id,
                    standard,
                    title,
                    domain,
                    summary,
                    invariants,
                    keywords
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clause.clause_id,
                    clause.standard,
                    clause.title,
                    clause.domain,
                    clause.summary,
                    invariants_text,
                    keywords_text,
                ),
            )

    def ingest_run(
        self,
        run_id: str,
        intent: str,
        verdict: str,
        failure_class: str,
        summary: str,
        artifacts: dict[str, Any],
        chain_sha256: str,
    ) -> None:
        """Ingest or update a pipeline execution run and its failure/win metadata."""
        artifacts_json = json.dumps(artifacts, sort_keys=True)
        artifacts_text = _flatten_for_text(artifacts)
        embedding_json = (
            json.dumps(
                self._embedder(
                    _run_document_text(
                        run_id,
                        intent,
                        verdict,
                        failure_class,
                        summary,
                        artifacts_text,
                    )
                )
            )
            if self._embedder is not None
            else None
        )

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id,
                    intent,
                    verdict,
                    failure_class,
                    summary,
                    artifacts_json,
                    chain_sha256,
                    embedding_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    intent = excluded.intent,
                    verdict = excluded.verdict,
                    failure_class = excluded.failure_class,
                    summary = excluded.summary,
                    artifacts_json = excluded.artifacts_json,
                    chain_sha256 = excluded.chain_sha256,
                    embedding_json = excluded.embedding_json
                """,
                (
                    run_id,
                    intent,
                    verdict,
                    failure_class,
                    summary,
                    artifacts_json,
                    chain_sha256,
                    embedding_json,
                ),
            )
            self._conn.execute(
                "DELETE FROM runs_fts WHERE run_id = ?",
                (run_id,),
            )
            self._conn.execute(
                """
                INSERT INTO runs_fts (
                    run_id,
                    intent,
                    verdict,
                    failure_class,
                    summary,
                    artifacts_text
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    intent,
                    verdict,
                    failure_class,
                    summary,
                    artifacts_text,
                ),
            )

    @staticmethod
    def _row_to_spec_hit(
        row: sqlite3.Row,
        score: float,
        snippet: str | None = None,
    ) -> SearchHit:
        return SearchHit(
            kind="spec",
            item_id=row["clause_id"],
            title=row["title"],
            score=float(score),
            snippet=snippet if snippet is not None else row["summary"],
            metadata={
                "clause_id": row["clause_id"],
                "standard": row["standard"],
                "domain": row["domain"],
                "summary": row["summary"],
                "invariants": json.loads(row["invariants_json"]),
                "keywords": json.loads(row["keywords_json"]),
            },
        )

    @staticmethod
    def _row_to_run_hit(
        row: sqlite3.Row,
        score: float,
        snippet: str | None = None,
    ) -> SearchHit:
        return SearchHit(
            kind="run",
            item_id=row["run_id"],
            title=row["intent"],
            score=float(score),
            snippet=snippet if snippet is not None else row["summary"],
            metadata={
                "run_id": row["run_id"],
                "intent": row["intent"],
                "verdict": row["verdict"],
                "failure_class": row["failure_class"],
                "summary": row["summary"],
                "artifacts": json.loads(row["artifacts_json"]),
                "chain_sha256": row["chain_sha256"],
            },
        )

    def search_specs(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Search specification clauses using FTS5 BM25 ranking."""
        if top_k <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        rows = self._conn.execute(
            """
            SELECT
                s.*,
                -bm25(specs_fts, 3.0, 2.0, 2.5, 1.5, 1.0, 1.5, 2.0) AS relevance,
                snippet(specs_fts, -1, '', '', '...', 32) AS match_snippet
            FROM specs_fts
            JOIN specs AS s ON s.clause_id = specs_fts.clause_id
            WHERE specs_fts MATCH ?
            ORDER BY bm25(specs_fts, 3.0, 2.0, 2.5, 1.5, 1.0, 1.5, 2.0) ASC
            LIMIT ?
            """,
            (fts_query, top_k),
        ).fetchall()

        return [
            self._row_to_spec_hit(
                row,
                score=max(0.0, float(row["relevance"])),
                snippet=row["match_snippet"] or row["summary"],
            )
            for row in rows
        ]

    def search_runs(
        self,
        query: str,
        verdict: str | None = None,
        top_k: int = 5,
    ) -> list[SearchHit]:
        """Search historical runs via FTS5 BM25 with optional verdict filter."""
        if top_k <= 0:
            return []

        if not query.strip():
            if verdict is None:
                return []
            rows = self._conn.execute(
                """
                SELECT *
                FROM runs
                WHERE UPPER(verdict) = UPPER(?)
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (verdict, top_k),
            ).fetchall()
            return [self._row_to_run_hit(row, score=1.0) for row in rows]

        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        if verdict is not None:
            rows = self._conn.execute(
                """
                SELECT
                    r.*,
                    -bm25(runs_fts, 2.0, 2.5, 1.0, 2.0, 1.5, 1.0) AS relevance,
                    snippet(runs_fts, -1, '', '', '...', 32) AS match_snippet
                FROM runs_fts
                JOIN runs AS r ON r.run_id = runs_fts.run_id
                WHERE runs_fts MATCH ?
                  AND UPPER(r.verdict) = UPPER(?)
                ORDER BY bm25(runs_fts, 2.0, 2.5, 1.0, 2.0, 1.5, 1.0) ASC
                LIMIT ?
                """,
                (fts_query, verdict, top_k),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT
                    r.*,
                    -bm25(runs_fts, 2.0, 2.5, 1.0, 2.0, 1.5, 1.0) AS relevance,
                    snippet(runs_fts, -1, '', '', '...', 32) AS match_snippet
                FROM runs_fts
                JOIN runs AS r ON r.run_id = runs_fts.run_id
                WHERE runs_fts MATCH ?
                ORDER BY bm25(runs_fts, 2.0, 2.5, 1.0, 2.0, 1.5, 1.0) ASC
                LIMIT ?
                """,
                (fts_query, top_k),
            ).fetchall()

        return [
            self._row_to_run_hit(
                row,
                score=max(0.0, float(row["relevance"])),
                snippet=row["match_snippet"] or row["summary"],
            )
            for row in rows
        ]

    def hybrid_search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Search specs and runs using BM25 + optional vector RRF blending."""
        if top_k <= 0 or not query.strip():
            return []

        if self._embedder is None:
            combined = self.search_specs(query, top_k=top_k) + self.search_runs(
                query, top_k=top_k
            )
            combined.sort(key=lambda h: (-h.score, h.kind, h.item_id))
            return combined[:top_k]

        candidate_limit = max(top_k * 4, 25)
        bm25_hits = self.search_specs(
            query, top_k=candidate_limit
        ) + self.search_runs(query, top_k=candidate_limit)
        bm25_hits.sort(key=lambda h: (-h.score, h.kind, h.item_id))

        bm25_by_key: dict[tuple[str, str], tuple[int, SearchHit]] = {}
        for rank, hit in enumerate(bm25_hits, start=1):
            key = (hit.kind, hit.item_id)
            if key not in bm25_by_key:
                bm25_by_key[key] = (rank, hit)

        query_vec = self._embedder(query)
        vec_candidates: list[tuple[float, tuple[str, str], SearchHit]] = []

        for row in self._conn.execute("SELECT * FROM specs").fetchall():
            if row["embedding_json"] is not None:
                doc_vec = json.loads(row["embedding_json"])
            else:
                clause = SpecClause(
                    clause_id=row["clause_id"],
                    standard=row["standard"],
                    title=row["title"],
                    domain=row["domain"],
                    summary=row["summary"],
                    invariants=json.loads(row["invariants_json"]),
                    keywords=json.loads(row["keywords_json"]),
                )
                doc_vec = self._embedder(_spec_document_text(clause))
            sim = _cosine_similarity(query_vec, doc_vec)
            if sim > 0.0:
                key = ("spec", row["clause_id"])
                vec_candidates.append((sim, key, self._row_to_spec_hit(row, sim)))

        for row in self._conn.execute("SELECT * FROM runs").fetchall():
            if row["embedding_json"] is not None:
                doc_vec = json.loads(row["embedding_json"])
            else:
                artifacts_text = _flatten_for_text(json.loads(row["artifacts_json"]))
                doc_vec = self._embedder(
                    _run_document_text(
                        row["run_id"],
                        row["intent"],
                        row["verdict"],
                        row["failure_class"],
                        row["summary"],
                        artifacts_text,
                    )
                )
            sim = _cosine_similarity(query_vec, doc_vec)
            if sim > 0.0:
                key = ("run", row["run_id"])
                vec_candidates.append((sim, key, self._row_to_run_hit(row, sim)))

        vec_candidates.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
        vec_by_key: dict[tuple[str, str], tuple[int, float, SearchHit]] = {
            key: (rank, sim, hit)
            for rank, (sim, key, hit) in enumerate(vec_candidates, start=1)
        }

        all_keys = set(bm25_by_key) | set(vec_by_key)
        blended: list[tuple[float, float, float, SearchHit]] = []

        for key in all_keys:
            bm25_entry = bm25_by_key.get(key)
            vec_entry = vec_by_key.get(key)

            rrf_score = 0.0
            bm25_score = 0.0
            bm25_rank: int | None = None
            vec_sim = 0.0
            vec_rank: int | None = None

            if bm25_entry is not None:
                bm25_rank, bm25_hit = bm25_entry
                bm25_score = bm25_hit.score
                rrf_score += 1.0 / (_RRF_K + bm25_rank)
            if vec_entry is not None:
                vec_rank, vec_sim, vec_hit = vec_entry
                rrf_score += 1.0 / (_RRF_K + vec_rank)

            base_hit = bm25_entry[1] if bm25_entry is not None else vec_entry[2]  # type: ignore[index]
            enriched_metadata = dict(base_hit.metadata)
            enriched_metadata.update(
                {
                    "retrieval": "hybrid",
                    "bm25_score": bm25_score,
                    "bm25_rank": bm25_rank,
                    "vector_similarity": vec_sim,
                    "vector_rank": vec_rank,
                }
            )
            blended_hit = SearchHit(
                kind=base_hit.kind,
                item_id=base_hit.item_id,
                title=base_hit.title,
                score=rrf_score,
                snippet=base_hit.snippet,
                metadata=enriched_metadata,
            )
            blended.append((rrf_score, vec_sim, bm25_score, blended_hit))

        blended.sort(
            key=lambda item: (-item[0], -item[1], -item[2], item[3].kind, item[3].item_id)
        )
        return [item[3] for item in blended[:top_k]]
