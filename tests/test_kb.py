"""Unit tests for the continuum-6g curated spec corpus and hybrid knowledge base."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from continuum6g.corpus import DEFAULT_SPEC_CORPUS, SpecClause
from continuum6g.kb import HybridKnowledgeBase, SearchHit


def _mock_embedder(text: str) -> list[float]:
    """Deterministic 4-D concept embedder for offline hybrid search tests.

    Dimensions represent:
      0: CHO / mobility / handover
      1: NETCONF / O1 / datastore configuration
      2: E3AP / dApp / PRB blanking / sub-10ms spectrum safety
      3: PM counters / RRC.ConnMean / telemetry
    """
    lowered = text.lower()
    vec = [0.0, 0.0, 0.0, 0.0]
    if any(
        tok in lowered
        for tok in ("cho", "handover", "38.331", "38.300", "a3", "mobility", "ping-pong")
    ):
        vec[0] += 1.0
    if any(
        tok in lowered
        for tok in ("netconf", "edit-config", "confirmed-commit", "rfc 6241", "wg10", "o1")
    ):
        vec[1] += 1.0
    if any(
        tok in lowered
        for tok in ("e3ap", "dapp", "prb", "widening-only", "sub-10ms", "spectrum_guard")
    ):
        vec[2] += 1.0
    if any(tok in lowered for tok in ("rrc.connmean", "28.552", "pm counter", "telemetry")):
        vec[3] += 1.0
    return vec


class TestSpecCorpusAndKB(unittest.TestCase):
    def test_default_corpus_contains_required_clauses(self) -> None:
        self.assertGreaterEqual(len(DEFAULT_SPEC_CORPUS), 10)
        by_id = {clause.clause_id: clause for clause in DEFAULT_SPEC_CORPUS}
        expected_ids = [
            "3GPP TS 38.300 §9.2.3.4",
            "3GPP TS 38.331 §5.3.5.13",
            "3GPP TS 38.473 §8.3.4",
            "3GPP TS 28.541 §4.3.26",
            "3GPP TS 28.552 §5.1.1.4",
            "IETF RFC 6241 §7.2",
            "O-RAN WG10 O1",
            "O-RAN WG2",
            "O-RAN WG3 E2SM-RC",
            "O-RAN E3AP / dApp",
        ]
        for clause_id in expected_ids:
            self.assertIn(clause_id, by_id)
            clause = by_id[clause_id]
            self.assertTrue(clause.summary)
            self.assertTrue(clause.invariants)
            self.assertTrue(clause.keywords)

    def test_seed_default_corpus_and_upsert_idempotency(self) -> None:
        with HybridKnowledgeBase() as kb:
            count_first = kb.seed_default_corpus()
            count_second = kb.seed_default_corpus()
            self.assertEqual(count_first, len(DEFAULT_SPEC_CORPUS))
            self.assertEqual(count_second, len(DEFAULT_SPEC_CORPUS))

            updated = SpecClause(
                clause_id="3GPP TS 38.331 §5.3.5.13",
                standard="3GPP TS 38.331",
                title="Updated CHO RRC Procedures",
                domain="rrc-mobility",
                summary="Updated CHO summary with unique_marker_xyz.",
                invariants=["Max 8 candidates"],
                keywords=["CHO", "unique_marker_xyz"],
            )
            kb.upsert_spec(updated)
            hits = kb.search_specs("unique_marker_xyz", top_k=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].item_id, "3GPP TS 38.331 §5.3.5.13")
            self.assertEqual(hits[0].title, "Updated CHO RRC Procedures")

    def test_bm25_queries_with_punctuation_and_operators(self) -> None:
        with HybridKnowledgeBase() as kb:
            kb.seed_default_corpus()

            cases = [
                ("RRC.ConnMean", "3GPP TS 28.552 §5.1.1.4"),
                ("E2SM-RC", "O-RAN WG3 E2SM-RC"),
                ("TS 38.331 CHO", "3GPP TS 38.331 §5.3.5.13"),
                ("widening-only PRB mask", "O-RAN E3AP / dApp"),
                ("<confirmed-commit>", "IETF RFC 6241 §7.2"),
            ]
            for query, expected_id in cases:
                with self.subTest(query=query):
                    hits = kb.search_specs(query, top_k=3)
                    self.assertTrue(hits, f"Expected hits for query {query!r}")
                    self.assertIsInstance(hits[0], SearchHit)
                    self.assertEqual(hits[0].kind, "spec")
                    self.assertEqual(hits[0].item_id, expected_id)
                    self.assertGreater(hits[0].score, 0.0)

            # Pathological syntax/punctuation inputs must never raise FTS5 errors.
            for tricky in [
                "",
                "   ",
                "---",
                "* ^ : ( ) + - / § < >",
                "AND OR NOT NEAR",
                'unclosed "quote test E2SM-RC',
                "a\x00b",
            ]:
                with self.subTest(tricky=tricky):
                    result = kb.search_specs(tricky, top_k=5)
                    self.assertIsInstance(result, list)

    def test_ingest_run_and_failure_memory_filtering(self) -> None:
        with HybridKnowledgeBase() as kb:
            kb.ingest_run(
                run_id="run-001",
                intent="Synthesize TS 38.331 CHO A3/A5 trigger at 160 km/h",
                verdict="FAIL",
                failure_class="RLF_SPIKE",
                summary="CHO execution fired late causing RLF spike above Q2 threshold.",
                artifacts={"q2_rlf_rate": 0.084, "a3_offset_db": 4},
                chain_sha256="a" * 64,
            )
            kb.ingest_run(
                run_id="run-002",
                intent="Synthesize TS 38.331 CHO A3/A5 trigger with hysteresis",
                verdict="PASS",
                failure_class="NONE",
                summary="CHO execution passed Q1/Q2/Q3 gates with zero RLF spike.",
                artifacts={"q2_rlf_rate": 0.002, "a3_offset_db": 2},
                chain_sha256="b" * 64,
            )
            kb.ingest_run(
                run_id="run-003",
                intent="Verify NETCONF confirmed-commit rollback",
                verdict="FAIL",
                failure_class="READBACK_MISMATCH",
                summary="Readback verification failed after candidate commit.",
                artifacts={"tx_id": "tx-99", "if_match": "rev-4"},
                chain_sha256="c" * 64,
            )

            cho_failures = kb.search_runs("CHO RLF", verdict="FAIL", top_k=5)
            self.assertEqual(len(cho_failures), 1)
            self.assertEqual(cho_failures[0].item_id, "run-001")
            self.assertEqual(cho_failures[0].kind, "run")
            self.assertEqual(cho_failures[0].metadata["verdict"], "FAIL")
            self.assertEqual(cho_failures[0].metadata["failure_class"], "RLF_SPIKE")
            self.assertEqual(cho_failures[0].metadata["chain_sha256"], "a" * 64)
            self.assertEqual(cho_failures[0].metadata["artifacts"]["a3_offset_db"], 4)

            cho_passes = kb.search_runs("CHO", verdict="PASS", top_k=5)
            self.assertEqual([h.item_id for h in cho_passes], ["run-002"])

            all_failures = kb.search_runs("", verdict="FAIL", top_k=10)
            self.assertEqual({h.item_id for h in all_failures}, {"run-001", "run-003"})

    def test_hybrid_search_offline_and_with_mock_embedder(self) -> None:
        # 1) Offline BM25-only fallback (embedder=None)
        with HybridKnowledgeBase(embedder=None) as offline_kb:
            offline_kb.seed_default_corpus()
            offline_kb.ingest_run(
                run_id="run-prb-1",
                intent="Enforce widening-only PRB mask union in dApp",
                verdict="PASS",
                failure_class="NONE",
                summary="Bitwise OR mask union verified under sub-10ms E3AP loop.",
                artifacts={"mask": "0xFF00"},
                chain_sha256="d" * 64,
            )
            offline_hits = offline_kb.hybrid_search("widening-only PRB mask", top_k=5)
            self.assertTrue(offline_hits)
            top_ids = {h.item_id for h in offline_hits[:2]}
            self.assertIn("O-RAN E3AP / dApp", top_ids)
            self.assertIn("run-prb-1", top_ids)

        # 2) Hybrid BM25 + vector RRF with deterministic mock embedder
        with HybridKnowledgeBase(embedder=_mock_embedder) as hybrid_kb:
            hybrid_kb.seed_default_corpus()
            hybrid_kb.ingest_run(
                run_id="run-cho-fail",
                intent="CHO anti-ping-pong mobility sweep",
                verdict="FAIL",
                failure_class="PING_PONG",
                summary="Excessive ping-pong during 120 km/h handover test.",
                artifacts={"speed_kmh": 120},
                chain_sha256="e" * 64,
            )

            # Purely semantic query with zero lexical overlap in corpus ("spectrum_guard")
            semantic_hits = hybrid_kb.hybrid_search("spectrum_guard", top_k=3)
            self.assertTrue(semantic_hits)
            self.assertEqual(len(semantic_hits), 1)
            self.assertEqual(semantic_hits[0].item_id, "O-RAN E3AP / dApp")
            self.assertEqual(semantic_hits[0].metadata["retrieval"], "hybrid")
            self.assertIsNone(semantic_hits[0].metadata["bm25_rank"])
            self.assertEqual(semantic_hits[0].metadata["vector_rank"], 1)
            self.assertGreater(semantic_hits[0].metadata["vector_similarity"], 0.5)

            # Combined lexical + vector match ranks dual-matched hit on top
            blended_hits = hybrid_kb.hybrid_search("TS 38.331 CHO", top_k=5)
            self.assertTrue(blended_hits)
            self.assertEqual(blended_hits[0].item_id, "3GPP TS 38.331 §5.3.5.13")
            self.assertIsNotNone(blended_hits[0].metadata["bm25_rank"])
            self.assertIsNotNone(blended_hits[0].metadata["vector_rank"])

    def test_file_backed_persistence_and_lazy_vector_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "kb.sqlite3")
            with HybridKnowledgeBase(db_path=db_file) as kb_writer:
                kb_writer.seed_default_corpus()
                kb_writer.ingest_run(
                    run_id="run-netconf-1",
                    intent="Test NETCONF confirmed-commit timeout",
                    verdict="PASS",
                    failure_class="NONE",
                    summary="Auto rollback verified after confirm-timeout.",
                    artifacts={"confirm_timeout_s": 30},
                    chain_sha256="f" * 64,
                )

            with HybridKnowledgeBase(
                db_path=db_file, embedder=_mock_embedder
            ) as kb_reader:
                hits = kb_reader.hybrid_search("confirmed-commit", top_k=4)
                self.assertTrue(hits)
                returned_ids = {h.item_id for h in hits}
                self.assertIn("IETF RFC 6241 §7.2", returned_ids)
                self.assertIn("run-netconf-1", returned_ids)


if __name__ == "__main__":
    unittest.main()
