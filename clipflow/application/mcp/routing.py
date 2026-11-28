"""Send image-heavy catalog requests to an API model while the agent keeps the decisions."""

from typing import Optional

from clipflow.contracts.inference import ModelRequest

# Shot descriptions, search checks and block summaries only look at images; an API answers
# them in parallel instead of one agent turn (~50 s) each.
API_SCHEMAS = frozenset({"SceneDescriptionBatch", "SearchVerification", "BlockSummary"})


class RoutedModel:
    """Route looking requests to ``api`` and every other request to the connected ``agent``."""

    supports_concurrent_requests = True

    def __init__(self, agent, api):
        self.agent, self.api = agent, api
        self.name, self.model = agent.name, agent.model

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def generate(self, request: ModelRequest, repair_hint: Optional[str] = None) -> str:
        target = self.api if request.response_schema.__name__ in API_SCHEMAS else self.agent
        return target.generate(request, repair_hint)
