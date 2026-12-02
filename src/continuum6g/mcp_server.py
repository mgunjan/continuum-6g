"""Lightweight pure-stdlib JSON-RPC 2.0 MCP server for continuum-6g."""

from __future__ import annotations

from dataclasses import asdict
import json
import sys
from typing import Any, TextIO
import uuid

from continuum6g.gates import PolicyGateEngine
from continuum6g.kb import HybridKnowledgeBase
from continuum6g.orchestrator import ContinuumOrchestrator
from continuum6g.provenance import ProvenanceChain
from continuum6g.substrates import ExperimentManifest, SubstrateRegistry

_PROTOCOL_VERSION = "2024-11-05"
_SERVER_VERSION = "0.1.0"


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err,
    }


_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "kb_search",
        "description": "Search curated 3GPP/O-RAN/IETF spec clauses and ingested run history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "kind": {
                    "type": "string",
                    "enum": ["hybrid", "specs", "runs"],
                    "default": "hybrid",
                },
                "top_k": {"type": "integer", "default": 5, "minimum": 1},
                "verdict": {
                    "type": "string",
                    "description": "Optional verdict filter when kind='runs'.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "kb_ingest",
        "description": "Ingest a verified or failed pipeline run into the hybrid knowledge base.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "intent": {"type": "string"},
                "verdict": {"type": "string"},
                "failure_class": {"type": "string", "default": "NONE"},
                "summary": {"type": "string", "default": ""},
                "artifacts": {"type": "object", "default": {}},
                "chain_sha256": {"type": "string", "default": ""},
            },
            "required": ["run_id", "intent", "verdict"],
        },
    },
    {
        "name": "run_substrate",
        "description": "Execute an ExperimentManifest on a registered verification substrate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "substrate": {"type": "string"},
                "scenario": {"type": "string"},
                "experiment_id": {"type": "string"},
                "parameters": {"type": "object", "default": {}},
                "kpi_thresholds": {"type": "object", "default": {}},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["substrate", "scenario"],
        },
    },
    {
        "name": "evaluate_gates",
        "description": "Run non-bypassable StaticHygiene, ControlPlane, and RfKpiSafety policy gates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff_text": {"type": ["string", "null"]},
                "control_plane_evidence": {"type": ["object", "null"]},
                "rf_metrics": {"type": ["object", "null"]},
            },
        },
    },
    {
        "name": "run_pipeline",
        "description": "Execute the full 6-stage verifiable pipeline with SHA-256 provenance.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "target_repo": {"type": "string", "default": "continuum-6g"},
                "substrate": {"type": "string", "default": "digital_twin"},
                "scenario": {"type": "string", "default": "cho_anti_pingpong_sweep"},
                "parameters": {"type": "object", "default": {}},
                "kpi_thresholds": {"type": "object", "default": {}},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["intent"],
        },
    },
    {
        "name": "verify_provenance",
        "description": "Verify cryptographic SHA-256 link integrity of a serialized ProvenanceChain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chain": {
                    "type": "object",
                    "description": "Serialized ProvenanceChain dictionary with 'nodes'.",
                },
            },
            "required": ["chain"],
        },
    },
]


class ContinuumMcpServer:
    """JSON-RPC 2.0 MCP server exposing deterministic continuum-6g verification tools."""

    def __init__(
        self,
        kb: HybridKnowledgeBase | None = None,
        registry: SubstrateRegistry | None = None,
        gate_engine: PolicyGateEngine | None = None,
        orchestrator: ContinuumOrchestrator | None = None,
    ) -> None:
        if kb is None:
            self.kb = HybridKnowledgeBase(":memory:")
            self.kb.seed_default_corpus()
            self._owns_kb = True
        else:
            self.kb = kb
            self._owns_kb = False

        self.registry = registry if registry is not None else SubstrateRegistry.default_registry()
        self.gate_engine = gate_engine if gate_engine is not None else PolicyGateEngine()
        self.orchestrator = (
            orchestrator
            if orchestrator is not None
            else ContinuumOrchestrator(
                kb=self.kb,
                registry=self.registry,
                gate_engine=self.gate_engine,
            )
        )

        self._tool_handlers = {
            "kb_search": self._tool_kb_search,
            "kb_ingest": self._tool_kb_ingest,
            "run_substrate": self._tool_run_substrate,
            "evaluate_gates": self._tool_evaluate_gates,
            "run_pipeline": self._tool_run_pipeline,
            "verify_provenance": self._tool_verify_provenance,
        }

    def close(self) -> None:
        if self._owns_kb:
            self.kb.close()

    def _require_str_arg(self, args: dict[str, Any], name: str) -> str:
        val = args.get(name)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Tool argument '{name}' must be a non-empty string")
        return val

    def _tool_kb_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = self._require_str_arg(args, "query")
        kind = str(args.get("kind", "hybrid"))
        top_k = int(args.get("top_k", 5))
        verdict = args.get("verdict")

        if kind == "specs":
            hits = self.kb.search_specs(query, top_k=top_k)
        elif kind == "runs":
            hits = self.kb.search_runs(
                query,
                verdict=str(verdict) if verdict is not None else None,
                top_k=top_k,
            )
        elif kind == "hybrid":
            hits = self.kb.hybrid_search(query, top_k=top_k)
        else:
            raise ValueError(f"Invalid search kind '{kind}'; expected 'hybrid', 'specs', or 'runs'")

        return {
            "query": query,
            "kind": kind,
            "count": len(hits),
            "hits": [asdict(hit) for hit in hits],
        }

    def _tool_kb_ingest(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id = self._require_str_arg(args, "run_id")
        intent = self._require_str_arg(args, "intent")
        verdict = self._require_str_arg(args, "verdict")
        failure_class = str(args.get("failure_class", "NONE"))
        summary = str(args.get("summary", ""))
        artifacts = args.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise ValueError("Tool argument 'artifacts' must be an object")
        chain_sha256 = str(args.get("chain_sha256", ""))

        self.kb.ingest_run(
            run_id=run_id,
            intent=intent,
            verdict=verdict,
            failure_class=failure_class,
            summary=summary,
            artifacts=artifacts,
            chain_sha256=chain_sha256,
        )
        return {
            "ingested": True,
            "run_id": run_id,
            "verdict": verdict,
            "failure_class": failure_class,
        }

    def _tool_run_substrate(self, args: dict[str, Any]) -> dict[str, Any]:
        substrate = self._require_str_arg(args, "substrate")
        scenario = self._require_str_arg(args, "scenario")
        experiment_id = str(args.get("experiment_id") or f"exp-{uuid.uuid4().hex[:8]}")
        parameters = args.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise ValueError("Tool argument 'parameters' must be an object")
        kpi_thresholds = args.get("kpi_thresholds") or {}
        if not isinstance(kpi_thresholds, dict):
            raise ValueError("Tool argument 'kpi_thresholds' must be an object")
        seed = int(args.get("seed", 42))

        adapter = self.registry.get(substrate)
        manifest = ExperimentManifest(
            experiment_id=experiment_id,
            scenario=scenario,
            parameters=dict(parameters),
            kpi_thresholds={str(k): float(v) for k, v in kpi_thresholds.items()},
            seed=seed,
        )
        result = adapter.run(manifest)
        return asdict(result)

    def _tool_evaluate_gates(self, args: dict[str, Any]) -> dict[str, Any]:
        diff_text = args.get("diff_text")
        control_plane_evidence = args.get("control_plane_evidence")
        rf_metrics = args.get("rf_metrics")

        passed, results, failure_class = self.gate_engine.evaluate(
            diff_text=diff_text,
            control_plane_evidence=control_plane_evidence,
            rf_metrics=rf_metrics,
        )
        return {
            "passed": passed,
            "failure_class": failure_class.value,
            "results": [gr.to_dict() for gr in results],
        }

    def _tool_run_pipeline(self, args: dict[str, Any]) -> dict[str, Any]:
        intent = self._require_str_arg(args, "intent")
        target_repo = str(args.get("target_repo", "continuum-6g"))
        substrate = str(args.get("substrate", "digital_twin"))
        scenario = str(args.get("scenario", "cho_anti_pingpong_sweep"))
        parameters = args.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("Tool argument 'parameters' must be an object")
        kpi_thresholds = args.get("kpi_thresholds")
        if kpi_thresholds is not None and not isinstance(kpi_thresholds, dict):
            raise ValueError("Tool argument 'kpi_thresholds' must be an object")
        seed = int(args.get("seed", 42))

        result = self.orchestrator.run(
            intent=intent,
            target_repo=target_repo,
            substrate=substrate,
            scenario=scenario,
            parameters=parameters,
            kpi_thresholds=kpi_thresholds,
            seed=seed,
        )
        return result.to_dict()

    def _tool_verify_provenance(self, args: dict[str, Any]) -> dict[str, Any]:
        chain_data = args.get("chain")
        if chain_data is None and "nodes" in args:
            chain_data = args
        if not isinstance(chain_data, dict):
            raise ValueError("Tool argument 'chain' must be a serialized ProvenanceChain object")
        parsed = ProvenanceChain.from_dict(chain_data)
        verified, message = parsed.verify()
        return {
            "verified": verified,
            "message": message,
            "node_count": len(parsed),
            "root_sha256": parsed.root_sha256,
            "head_sha256": parsed.head_sha256,
        }

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a single JSON-RPC 2.0 MCP request and return a JSON-RPC 2.0 response."""
        if not isinstance(request, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

        req_id = request.get("id")
        if request.get("jsonrpc") != "2.0":
            return _jsonrpc_error(req_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: 'method' must be a non-empty string")

        params = request.get("params")
        if params is not None and not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'params' must be an object")
        params_dict = params or {}

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "continuum-6g",
                        "version": _SERVER_VERSION,
                    },
                },
            )

        if method in ("notifications/initialized", "ping"):
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": list(_TOOL_DEFINITIONS)})

        if method == "tools/call":
            tool_name = params_dict.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")

            handler = self._tool_handlers.get(tool_name)
            if handler is None:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: '{tool_name}'")

            raw_args = params_dict.get("arguments", {})
            if raw_args is None:
                raw_args = {}
            if not isinstance(raw_args, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

            try:
                payload = handler(raw_args)
            except (KeyError, TypeError, ValueError) as exc:
                return _jsonrpc_error(req_id, -32602, f"Tool '{tool_name}' invalid arguments: {exc}")
            except Exception as exc:  # pragma: no cover - defensive boundary
                return _jsonrpc_error(req_id, -32603, f"Tool '{tool_name}' execution failed: {exc}")

            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, sort_keys=True),
                        }
                    ],
                    "structuredContent": payload,
                    "isError": False,
                },
            )

        return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Read newline-delimited JSON-RPC messages from stdin and write responses to stdout."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue

            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(err_resp, sort_keys=True) + "\n")
                out_stream.flush()
                continue

            if not isinstance(message, dict):
                err_resp = _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")
                out_stream.write(json.dumps(err_resp, sort_keys=True) + "\n")
                out_stream.flush()
                continue

            # JSON-RPC 2.0 notifications omit "id" and expect no response.
            if "id" not in message and str(message.get("method", "")).startswith("notifications/"):
                self.handle_request(message)
                continue

            response = self.handle_request(message)
            out_stream.write(json.dumps(response, sort_keys=True) + "\n")
            out_stream.flush()
