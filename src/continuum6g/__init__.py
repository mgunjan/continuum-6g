"""continuum-6g: Lab-to-field verifiable 6G agentic synthesis & assurance framework."""

from continuum6g.corpus import DEFAULT_SPEC_CORPUS, SpecClause
from continuum6g.gates import (
    ControlPlaneGate,
    GateResult,
    PolicyGateEngine,
    RfKpiSafetyGate,
    StaticHygieneGate,
)
from continuum6g.kb import HybridKnowledgeBase, SearchHit
from continuum6g.llm import (
    LlmCodeWriter,
    LlmProvider,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    StdlibHttpLlmProvider,
    detect_live_provider,
)
from continuum6g.mcp_server import ContinuumMcpServer
from continuum6g.orchestrator import ContinuumOrchestrator, PipelineResult
from continuum6g.provenance import (
    ProvenanceChain,
    ProvenanceNode,
    canonical_json,
    sha256_hex,
)
from continuum6g.router import (
    BudgetExceededError,
    CircuitBreakerOpenError,
    ModelRouter,
    ModelTier,
    StageRoute,
)
from continuum6g.schemas import (
    EvidenceScorecard,
    FailureClass,
    ImplementationPlan,
    IngestRecord,
    PatchArtifact,
    SchemaValidationError,
    SpecBrief,
    TestArtifact,
)
from continuum6g.substrates import (
    DigitalTwinAdapter,
    ExperimentManifest,
    HilOtaAdapter,
    ProtocolSimAdapter,
    SubstrateAdapter,
    SubstrateRegistry,
    SubstrateResult,
)

__version__ = "0.1.0"

__all__ = [
    "BudgetExceededError",
    "CircuitBreakerOpenError",
    "ContinuumMcpServer",
    "ContinuumOrchestrator",
    "ControlPlaneGate",
    "DEFAULT_SPEC_CORPUS",
    "DigitalTwinAdapter",
    "EvidenceScorecard",
    "ExperimentManifest",
    "FailureClass",
    "GateResult",
    "HilOtaAdapter",
    "HybridKnowledgeBase",
    "ImplementationPlan",
    "IngestRecord",
    "LlmCodeWriter",
    "LlmProvider",
    "LlmProviderError",
    "LlmRequest",
    "LlmResponse",
    "ModelRouter",
    "ModelTier",
    "PatchArtifact",
    "PipelineResult",
    "PolicyGateEngine",
    "ProtocolSimAdapter",
    "ProvenanceChain",
    "ProvenanceNode",
    "RfKpiSafetyGate",
    "SchemaValidationError",
    "SearchHit",
    "SpecBrief",
    "SpecClause",
    "StageRoute",
    "StaticHygieneGate",
    "StdlibHttpLlmProvider",
    "SubstrateAdapter",
    "SubstrateRegistry",
    "SubstrateResult",
    "TestArtifact",
    "__version__",
    "canonical_json",
    "detect_live_provider",
    "sha256_hex",
]
