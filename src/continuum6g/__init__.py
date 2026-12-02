"""continuum-6g: Lab-to-field verifiable 6G agentic synthesis & assurance framework."""

from continuum6g.corpus import DEFAULT_SPEC_CORPUS, SpecClause
from continuum6g.kb import HybridKnowledgeBase, SearchHit

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_SPEC_CORPUS",
    "HybridKnowledgeBase",
    "SearchHit",
    "SpecClause",
    "__version__",
]
