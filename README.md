# continuum-6g

**Offline-first, zero-Docker orchestration skeleton for schema-first 6G spec-to-evidence workflows.**

`continuum-6g` is a pure Python 3.10+ stdlib framework that implements a 6-stage SHA-256-chained pipeline (`SpecAnalyzer → CodeAnalyzer → CodeWriter → TestRunner → Analyzer → Ingest`), non-bypassable policy gates, a SQLite FTS5 knowledge base, deterministic simulation/digital-twin substrates, and a JSON-RPC 2.0 MCP tool server.

## 30-Second Quickstart

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m continuum6g.cli run --intent "Implement CHO per TS 38.331 with anti-ping-pong"
```

## Status & Honesty Matrix (v0.1.0)

| Component | Status | What It Actually Does Today |
|---|---|---|
| Stage contracts & SHA-256 `ProvenanceChain` (`schemas.py`, `provenance.py`) | **Implemented** | Strict dataclass validation, canonical JSON SHA-256 chaining, tamper detection. |
| `PolicyGateEngine` (`gates.py`) | **Implemented** | Static hygiene checks, control-plane `tx-id` / `if-match` / widening-only PRB mask checks, RF KPI threshold checks. |
| `HybridKnowledgeBase` (`kb.py`, `corpus.py`) | **Implemented (small curated corpus)** | SQLite FTS5 (BM25) + pluggable vector-embedder RRF hook, seeded with **10 hand-curated** 3GPP/O-RAN/IETF clause summaries and ingested run history. |
| `ProtocolSimAdapter` & `DigitalTwinAdapter` (`substrates.py`) | **Simulated (deterministic)** | Deterministic Python simulations of O1 `if-match` CAS, E3 PRB mask monotonicity, O1+E3 PRB blanking, and a `3–200 km/h` CHO + anti-ping-pong sweep. |
| `ContinuumOrchestrator` & `ContinuumMcpServer` (`orchestrator.py`, `mcp_server.py`, `cli.py`) | **Implemented (live LLM + offline fallback)** | Full 6-stage self-healing retry loop, CLI (`--live-llm` for live synthesis), and 6-tool JSON-RPC 2.0 MCP server. Uses a deterministic fallback `CodeWriter` in offline CI or when no provider env var is set, and supports custom `code_writer_hook` backends. |
| `StdlibHttpLlmProvider` & `LlmCodeWriter` (`llm.py`) | **Implemented (stdlib HTTP)** | Real zero-dependency `urllib.request` client supporting OpenAI, Anthropic, Gemini, and Ollama via `detect_live_provider()` and `--live-llm` (with deterministic offline fallback when unconfigured). |
| `ModelRouter` (`router.py`) | **Implemented (policy & accounting)** | Selects model tiers, enforces USD/token budgets and failure circuit breakers, and accounts real token usage & costs from `LlmCodeWriter` (`llm.py`) as well as offline runs. |
| `HilOtaAdapter` (`substrates.py`) | **Interface Stub / Dry-Run** | Dry-run readiness check and `calibrate_twin_from_field()` math hook; **not** connected to live OAI/srsRAN/USRP hardware yet. |

## Related Repositories

- [`o1-evidence-demo`](https://github.com/mgunjan/o1-evidence-demo): IEEE RRSA 2026 paper, slides, and 3-server O1 attribution benchmark (`netopeer2`, `Clixon`, `o1-netconfd-rs`).
- [`o1-netconfd-rs`](https://github.com/mgunjan/o1-netconfd-rs): Reference Rust O1 NETCONF-over-SSH2 server (`tx-id`, RFC 6470 replay, `if-match` CAS, WG2 priority leases).
- [`autonomous-ran-assurance`](https://github.com/mgunjan/autonomous-ran-assurance): Cross-layer `Q1/Q2/Q3` assurance harness and 3GPP RF twin / E3 bridge experiments.

## License

Apache-2.0 — Independent Researcher.
