# continuum-6g

**Lab-to-field verifiable 6G agentic synthesis & assurance framework.**

`continuum-6g` closes the loop from **3GPP / O-RAN / IETF specifications** through **AI-assisted code synthesis**, **digital-twin & protocol verification**, and **cryptographically chained runtime evidence** — runnable locally with zero Docker required, and architected to graduate unchanged to hardware-in-the-loop (HIL) and over-the-air (OTA) testbeds.

## Architecture

```text
  Intent (3GPP / O-RAN / IETF clause, KPI anomaly, or research hypothesis)
                                   │
                                   ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 6-Stage Verifiable Pipeline (SHA-256 chained artifacts)             │
  │  (1) SpecAnalyzer ──► (2) CodeAnalyzer ──► (3) CodeWriter           │
  │         ▲                                         │                 │
  │         │          ┌── Self-Healing Retry Loop ◄──┘                 │
  │         │          ▼                                                │
  │  (6) Ingest ◄── (5) Analyzer ◄── (4) TestRunner (Policy Gates)      │
  └──────┬───────────────────────────────┬──────────────────────────────┘
         │                               │
         ▼                               ▼
  Hybrid Knowledge Base           Pluggable SubstrateAdapter
  • SQLite FTS5 (BM25) +          • ProtocolSimAdapter (CI wire checks)
    optional vector hook          • DigitalTwinAdapter (MAVERIC RF + CHO
  • 3GPP/O-RAN/IETF corpus          3–200 km/h anti-ping-pong + O1/E3)
  • Past runs & failure memory    • HilOtaAdapter (OAI/srsRAN/USRP hook)
         │
         ▼
  AI-Ready Surface: Python SDK • CLI • JSON-RPC MCP Server • ModelRouter
```

## Core Pillars

1. **Schema-First Contracts & SHA-256 Provenance**: Every stage emits a strictly validated JSON artifact linked by parent digest (`SpecBrief → ImplementationPlan → PatchArtifact → TestArtifact → EvidenceScorecard → IngestRecord`).
2. **AI-Ready Agent Surface**: Native JSON-RPC MCP tool server + tiered `ModelRouter` (frontier planner/reviewer + cheap/local parallel coders with retry & budget circuit breakers).
3. **Non-Bypassable Policy Gates**: Static/hygiene gate, control-plane safety gate (`tx-id`, `if-match` CAS, priority leases, widening-only PRB masks), and RF/KPI regression gate (`Q1`/`Q2`/`Q3`).
4. **Offline-First Hybrid Knowledge Base**: SQLite FTS5 (BM25) + pluggable vector embeddings over curated 3GPP/O-RAN/IETF spec clauses and ingested run history (wins + failure post-mortems).
5. **Lab-to-Field `SubstrateAdapter`**: Identical experiment manifests across deterministic protocol simulation, RF digital twin (including `TS 38.331` CHO + `E2SM-RC` anti-ping-pong sweeps), and HIL/OTA adapters.

## Ecosystem

- [`o1-netconfd-rs`](https://github.com/mgunjan/o1-netconfd-rs): Rust O-RAN O1 NETCONF/YANG southbound server with transaction provenance, `if-match` CAS, WG2 priority leases, and E3 dApp widening-only PRB masks.
- [`autonomous-ran-assurance`](https://github.com/mgunjan/autonomous-ran-assurance): `Q1/Q2/Q3` assurance harness bridging `o1-netconfd-rs`, MAVERIC RF digital twin, and `libe3` O1+E3 cross-interface experiments.
- `continuum-6g` *(this repo)*: Spec-to-code-to-evidence orchestrator, hybrid spec KB, policy gates, and MCP agent surface.

## Quickstart

```bash
python3 -m unittest discover -s tests -v
```

## License

Apache-2.0 — Independent Researcher.
