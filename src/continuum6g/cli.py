"""Command-line interface for continuum-6g pipeline, KB, substrates, and MCP server."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from continuum6g.kb import HybridKnowledgeBase
from continuum6g.llm import LlmCodeWriter, detect_live_provider
from continuum6g.mcp_server import ContinuumMcpServer
from continuum6g.orchestrator import ContinuumOrchestrator
from continuum6g.router import ModelRouter
from continuum6g.substrates import ExperimentManifest, SubstrateRegistry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="continuum6g",
        description="Lab-to-field verifiable 6G agentic synthesis & assurance CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Execute the 6-stage verifiable pipeline with SHA-256 provenance.",
    )
    run_parser.add_argument("--intent", required=True, help="Synthesis or verification intent.")
    run_parser.add_argument("--target-repo", default="continuum-6g", help="Target repository name.")
    run_parser.add_argument("--substrate", default="digital_twin", help="Substrate adapter name.")
    run_parser.add_argument(
        "--scenario",
        default="cho_anti_pingpong_sweep",
        help="Verification scenario identifier.",
    )
    run_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    run_parser.add_argument("--db", default=":memory:", help="SQLite knowledge base path.")
    run_parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Use a live LLM provider from env (falls back to offline deterministic CodeWriter if unset).",
    )
    run_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit compact single-line JSON output.",
    )

    kb_parser = subparsers.add_parser(
        "kb-search",
        help="Search the hybrid 3GPP/O-RAN/IETF spec and run knowledge base.",
    )
    kb_parser.add_argument("--query", required=True, help="Search query string.")
    kb_parser.add_argument("--top-k", type=int, default=5, help="Maximum hits to return.")
    kb_parser.add_argument(
        "--kind",
        choices=("hybrid", "specs", "runs"),
        default="hybrid",
        help="Search index scope.",
    )
    kb_parser.add_argument("--db", default=":memory:", help="SQLite knowledge base path.")

    sub_parser = subparsers.add_parser(
        "substrate-run",
        help="Execute an experiment scenario directly on a verification substrate.",
    )
    sub_parser.add_argument("--substrate", default="digital_twin", help="Substrate adapter name.")
    sub_parser.add_argument(
        "--scenario",
        default="cho_anti_pingpong_sweep",
        help="Scenario identifier.",
    )
    sub_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    sub_parser.add_argument(
        "--experiment-id",
        default="cli-experiment",
        help="Experiment manifest identifier.",
    )

    mcp_parser = subparsers.add_parser(
        "mcp-serve",
        help="Start the JSON-RPC 2.0 MCP server over stdio.",
    )
    mcp_parser.add_argument("--db", default=":memory:", help="SQLite knowledge base path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for continuum-6g."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "run":
        with HybridKnowledgeBase(args.db) as kb:
            kb.seed_default_corpus()
            registry = SubstrateRegistry.default_registry()
            router = ModelRouter()
            code_writer_hook = None
            if args.live_llm:
                provider = detect_live_provider()
                if provider is not None:
                    code_writer_hook = LlmCodeWriter(provider=provider, router=router)
                else:
                    sys.stderr.write(
                        "Note: --live-llm enabled, but no provider key/host found in env "
                        "(OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, OLLAMA_HOST); "
                        "falling back to offline deterministic CodeWriter.\n"
                    )
            orchestrator = ContinuumOrchestrator(
                kb=kb,
                registry=registry,
                router=router,
                code_writer_hook=code_writer_hook,
            )
            result = orchestrator.run(
                intent=args.intent,
                target_repo=args.target_repo,
                substrate=args.substrate,
                scenario=args.scenario,
                seed=args.seed,
            )
            payload = result.to_dict()
            if args.json:
                sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
            else:
                sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0 if result.verdict == "PASS" else 1

    if args.command == "kb-search":
        with HybridKnowledgeBase(args.db) as kb:
            kb.seed_default_corpus()
            if args.kind == "specs":
                hits = kb.search_specs(args.query, top_k=args.top_k)
            elif args.kind == "runs":
                hits = kb.search_runs(args.query, top_k=args.top_k)
            else:
                hits = kb.hybrid_search(args.query, top_k=args.top_k)
            payload = {
                "query": args.query,
                "kind": args.kind,
                "count": len(hits),
                "hits": [asdict(hit) for hit in hits],
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0

    if args.command == "substrate-run":
        registry = SubstrateRegistry.default_registry()
        adapter = registry.get(args.substrate)
        manifest = ExperimentManifest(
            experiment_id=args.experiment_id,
            scenario=args.scenario,
            seed=args.seed,
        )
        result = adapter.run(manifest)
        sys.stdout.write(json.dumps(asdict(result), indent=2) + "\n")
        return 0 if result.passed else 1

    if args.command == "mcp-serve":
        with HybridKnowledgeBase(args.db) as kb:
            kb.seed_default_corpus()
            server = ContinuumMcpServer(kb=kb)
            server.serve_stdio()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
