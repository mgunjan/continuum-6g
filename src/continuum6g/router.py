"""Tiered model routing, budget accounting, and circuit-breaker guards."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any


class ModelTier(str, Enum):
    """Execution model tiers for planning, review, synthesis, and local fallback."""

    FRONTIER = "frontier"
    FAST = "fast"
    LOCAL = "local"


@dataclass(frozen=True)
class StageRoute:
    """Routing policy entry binding a pipeline stage to a model tier and cost rate."""

    stage: str
    tier: ModelTier
    model_name: str
    max_tokens: int
    cost_per_1k_tokens: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "tier": self.tier.value,
            "model_name": self.model_name,
            "max_tokens": self.max_tokens,
            "cost_per_1k_tokens": self.cost_per_1k_tokens,
        }


class BudgetExceededError(RuntimeError):
    """Raised when accumulated model spending reaches or exceeds max_budget_usd."""


class CircuitBreakerOpenError(RuntimeError):
    """Raised when consecutive failures for a stage reach max_consecutive_failures."""


_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")

_FRONTIER_STAGES: frozenset[str] = frozenset({"spec_analyzer", "code_analyzer", "pr_review"})
_FAST_OR_LOCAL_STAGES: frozenset[str] = frozenset({"code_writer", "analyzer"})

_TIER_DEFAULTS: dict[ModelTier, tuple[str, int, float]] = {
    ModelTier.FRONTIER: ("frontier-reasoner-v1", 8192, 0.015),
    ModelTier.FAST: ("fast-synthesis-v1", 4096, 0.002),
    ModelTier.LOCAL: ("local-coder-v1", 4096, 0.0),
}


def _normalize_stage(stage: str) -> str:
    """Normalize stage identifiers (e.g. 'SpecAnalyzer' or 'spec-analyzer') to snake_case."""
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("Stage name must be a non-empty str")
    cleaned = stage.strip().replace("-", "_").replace(" ", "_")
    cleaned = _ACRONYM_BOUNDARY_RE.sub(r"\1_\2", cleaned)
    cleaned = _CAMEL_BOUNDARY_RE.sub(r"_\1", cleaned)
    return cleaned.lower()


class ModelRouter:
    """Tiered model router enforcing per-run USD budget and per-stage circuit breakers."""

    def __init__(
        self,
        max_budget_usd: float = 5.0,
        max_consecutive_failures: int = 3,
        prefer_local: bool = False,
        routes: dict[str, StageRoute] | None = None,
    ) -> None:
        if max_budget_usd < 0.0:
            raise ValueError("max_budget_usd must be non-negative")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")

        self.max_budget_usd = float(max_budget_usd)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.prefer_local = bool(prefer_local)

        self._custom_routes: dict[str, StageRoute] = {}
        if routes is not None:
            for key, route in routes.items():
                self._custom_routes[_normalize_stage(key)] = route

        self.tokens_used: int = 0
        self.cost_usd: float = 0.0
        self.failures_by_stage: dict[str, int] = {}
        self.total_failures_by_stage: dict[str, int] = {}
        self.tokens_by_stage: dict[str, int] = {}

    def _resolve_route(self, canonical_stage: str) -> StageRoute:
        if canonical_stage in self._custom_routes:
            return self._custom_routes[canonical_stage]

        if canonical_stage in _FRONTIER_STAGES:
            tier = ModelTier.FRONTIER
        elif canonical_stage in _FAST_OR_LOCAL_STAGES:
            tier = ModelTier.LOCAL if self.prefer_local else ModelTier.FAST
        else:
            tier = ModelTier.LOCAL if self.prefer_local else ModelTier.FAST

        model_name, max_tokens, cost_per_1k = _TIER_DEFAULTS[tier]
        return StageRoute(
            stage=canonical_stage,
            tier=tier,
            model_name=model_name,
            max_tokens=max_tokens,
            cost_per_1k_tokens=cost_per_1k,
        )

    def select_route(self, stage: str) -> StageRoute:
        """Return the configured StageRoute unless budget or circuit-breaker guards trip."""
        canonical = _normalize_stage(stage)
        consecutive_failures = self.failures_by_stage.get(canonical, 0)
        if consecutive_failures >= self.max_consecutive_failures:
            raise CircuitBreakerOpenError(
                f"Circuit breaker open for stage '{canonical}' after "
                f"{consecutive_failures} consecutive failure(s)"
            )

        route = self._resolve_route(canonical)
        if self.cost_usd > self.max_budget_usd or (
            self.cost_usd >= self.max_budget_usd and route.cost_per_1k_tokens > 0.0
        ):
            raise BudgetExceededError(
                f"Model budget exceeded (${self.cost_usd:.6f} >= ${self.max_budget_usd:.6f}) "
                f"when selecting route for stage '{canonical}'"
            )

        return route

    def record_usage(
        self,
        stage: str,
        tokens: int,
        failed: bool = False,
    ) -> dict[str, Any]:
        """Record token consumption, USD cost, and success/failure state for a stage."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"tokens must be a non-negative int, got {tokens!r}")

        canonical = _normalize_stage(stage)
        route = self._resolve_route(canonical)
        call_cost = (tokens / 1000.0) * route.cost_per_1k_tokens

        self.tokens_used += tokens
        self.tokens_by_stage[canonical] = self.tokens_by_stage.get(canonical, 0) + tokens
        self.cost_usd += call_cost

        if failed:
            consecutive = self.failures_by_stage.get(canonical, 0) + 1
            self.failures_by_stage[canonical] = consecutive
            self.total_failures_by_stage[canonical] = (
                self.total_failures_by_stage.get(canonical, 0) + 1
            )
        else:
            consecutive = 0
            self.failures_by_stage[canonical] = 0

        budget_exceeded = self.cost_usd > self.max_budget_usd or (
            self.cost_usd >= self.max_budget_usd and route.cost_per_1k_tokens > 0.0
        )
        circuit_open = consecutive >= self.max_consecutive_failures

        return {
            "stage": canonical,
            "tier": route.tier.value,
            "model_name": route.model_name,
            "tokens": tokens,
            "call_cost_usd": round(call_cost, 6),
            "total_tokens": self.tokens_used,
            "total_cost_usd": round(self.cost_usd, 6),
            "failed": failed,
            "consecutive_failures": consecutive,
            "circuit_open": circuit_open,
            "budget_exceeded": budget_exceeded,
        }

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of router configuration and usage."""
        known_stages = (
            "spec_analyzer",
            "code_analyzer",
            "code_writer",
            "analyzer",
            "pr_review",
        )
        return {
            "prefer_local": self.prefer_local,
            "max_budget_usd": self.max_budget_usd,
            "max_consecutive_failures": self.max_consecutive_failures,
            "tokens_used": self.tokens_used,
            "cost_usd": round(self.cost_usd, 6),
            "remaining_budget_usd": round(max(0.0, self.max_budget_usd - self.cost_usd), 6),
            "failures_by_stage": dict(self.failures_by_stage),
            "total_failures_by_stage": dict(self.total_failures_by_stage),
            "tokens_by_stage": dict(self.tokens_by_stage),
            "open_circuits": sorted(
                stage
                for stage, count in self.failures_by_stage.items()
                if count >= self.max_consecutive_failures
            ),
            "routes": {
                stage: self._resolve_route(stage).to_dict() for stage in known_stages
            },
        }
