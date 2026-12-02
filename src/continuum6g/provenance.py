"""Canonical JSON hashing and SHA-256 linked provenance chain."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def canonical_json(payload: dict[str, Any]) -> str:
    """Serialize a dictionary into deterministic canonical JSON."""
    if not isinstance(payload, dict):
        raise TypeError(f"canonical_json expects a dict, got {type(payload).__name__}")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_hex(data: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a UTF-8 string."""
    if not isinstance(data, str):
        raise TypeError(f"sha256_hex expects a str, got {type(data).__name__}")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compute_node_hash(
    stage: str,
    payload: dict[str, Any],
    parent_sha256: str | None,
    timestamp_utc: str,
) -> str:
    envelope = {
        "stage": stage,
        "payload": payload,
        "parent_sha256": parent_sha256,
        "timestamp_utc": timestamp_utc,
    }
    return sha256_hex(canonical_json(envelope))


@dataclass
class ProvenanceNode:
    """Single cryptographically linked artifact entry in a provenance chain."""

    stage: str
    payload: dict[str, Any]
    parent_sha256: str | None
    sha256: str
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "payload": copy.deepcopy(self.payload),
            "parent_sha256": self.parent_sha256,
            "sha256": self.sha256,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceNode:
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for ProvenanceNode, got {type(data).__name__}")
        required = ("stage", "payload", "parent_sha256", "sha256", "timestamp_utc")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing ProvenanceNode field(s): {', '.join(missing)}")
        if not isinstance(data["stage"], str) or not data["stage"].strip():
            raise ValueError("ProvenanceNode 'stage' must be a non-empty str")
        if not isinstance(data["payload"], dict):
            raise ValueError("ProvenanceNode 'payload' must be a dict")
        if data["parent_sha256"] is not None and not isinstance(data["parent_sha256"], str):
            raise ValueError("ProvenanceNode 'parent_sha256' must be a str or None")
        if not isinstance(data["sha256"], str) or not data["sha256"].strip():
            raise ValueError("ProvenanceNode 'sha256' must be a non-empty str")
        if not isinstance(data["timestamp_utc"], str) or not data["timestamp_utc"].strip():
            raise ValueError("ProvenanceNode 'timestamp_utc' must be a non-empty str")
        return cls(
            stage=data["stage"],
            payload=copy.deepcopy(data["payload"]),
            parent_sha256=data["parent_sha256"],
            sha256=data["sha256"],
            timestamp_utc=data["timestamp_utc"],
        )


class ProvenanceChain:
    """Append-only SHA-256 linked chain of pipeline stage payloads."""

    def __init__(self, nodes: list[ProvenanceNode] | None = None) -> None:
        self.nodes: list[ProvenanceNode] = list(nodes) if nodes is not None else []

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def root_sha256(self) -> str | None:
        return self.nodes[0].sha256 if self.nodes else None

    @property
    def head_sha256(self) -> str | None:
        return self.nodes[-1].sha256 if self.nodes else None

    def append(
        self,
        stage: str,
        payload: dict[str, Any],
        *,
        timestamp_utc: str | None = None,
    ) -> ProvenanceNode:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("Stage name must be a non-empty str")
        if not isinstance(payload, dict):
            raise TypeError(f"Payload must be a dict, got {type(payload).__name__}")

        stored_payload = copy.deepcopy(payload)
        parent = self.head_sha256
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
        digest = _compute_node_hash(stage, stored_payload, parent, ts)
        node = ProvenanceNode(
            stage=stage,
            payload=stored_payload,
            parent_sha256=parent,
            sha256=digest,
            timestamp_utc=ts,
        )
        self.nodes.append(node)
        return node

    def verify(self) -> tuple[bool, str]:
        if not self.nodes:
            return True, "Empty provenance chain (valid)"

        for idx, node in enumerate(self.nodes):
            expected_parent = None if idx == 0 else self.nodes[idx - 1].sha256
            if node.parent_sha256 != expected_parent:
                return (
                    False,
                    f"Parent hash mismatch at index {idx} (stage={node.stage}): "
                    f"expected {expected_parent}, got {node.parent_sha256}",
                )
            try:
                expected_sha = _compute_node_hash(
                    node.stage,
                    node.payload,
                    node.parent_sha256,
                    node.timestamp_utc,
                )
            except (TypeError, ValueError) as exc:
                return False, f"Serialization error at index {idx} (stage={node.stage}): {exc}"

            if node.sha256 != expected_sha:
                return (
                    False,
                    f"SHA-256 mismatch at index {idx} (stage={node.stage}): "
                    f"expected {expected_sha}, got {node.sha256}",
                )

        return True, f"Verified {len(self.nodes)} provenance node(s)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_sha256": self.root_sha256,
            "head_sha256": self.head_sha256,
            "nodes": [node.to_dict() for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceChain:
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for ProvenanceChain, got {type(data).__name__}")
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            raise ValueError("ProvenanceChain 'nodes' must be a list")
        nodes = [ProvenanceNode.from_dict(item) for item in raw_nodes]
        return cls(nodes=nodes)
