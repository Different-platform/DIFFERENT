"""Optional cross-encoder reranking of retrieval candidates (Phase 7).

Vector and keyword search score a question and a codebook entry separately
and compare the results. A cross-encoder reads the two together, which ranks
more accurately and costs more, so it only reorders the top RERANK_POOL fused
candidates of each concept.

Off unless RERANKER_MODEL names a model. The model is loaded once and kept,
like the embedding model; the Docker image must contain it, because Hugging
Face is offline at runtime on Railway.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

from services.api.config import settings
from services.api.domain import Hit

logger = logging.getLogger(__name__)

#: Fused candidates the reranker rereads per concept and year.
RERANK_POOL = 30


def passage_text(hit: Hit) -> str:
    """What the reranker reads for a candidate: the same fields ingestion
    embeds (jobs/ingest/records.py build_embed_text), rebuilt from the hit
    because `embed_text` is not loaded with search results."""
    lines = [f"{hit.variable_name}: {hit.description}" if hit.description else hit.variable_name]
    if hit.section_name:
        lines.append(f"Section: {hit.section_name}")
    if hit.question_text:
        lines.append(f"Question: {hit.question_text}")
    if hit.universe_description:
        lines.append(f"Asked of: {hit.universe_description}")
    if hit.keywords:
        lines.append(f"Keywords: {hit.keywords}")
    labels = [vl.label for vl in hit.substantive_labels][:12]
    if labels:
        lines.append("Responses: " + "; ".join(labels))
    return "\n".join(lines)


class Reranker:
    """Lazily loaded sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=512)
        return self._model

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        values = self.model.predict(
            [(query, passage) for passage in passages],
            batch_size=32,
            show_progress_bar=False,
        )
        return [float(v) for v in values]


_reranker: Reranker | None = None
_loaded_for: str | None = None


def get_reranker() -> Reranker | None:
    """The configured reranker, or None when RERANKER_MODEL is empty."""
    global _reranker, _loaded_for
    name = settings.reranker_model.strip()
    if not name:
        return None
    if _reranker is None or _loaded_for != name:
        _reranker, _loaded_for = Reranker(name), name
    return _reranker


async def rerank(query: str, hits: list[Hit], reranker: Reranker) -> list[Hit]:
    """Reorder the first RERANK_POOL hits by cross-encoder score, best first.

    Hits past the pool keep their order after the reranked ones. The fused
    `score` is replaced by a value that preserves the new order and stays
    below the score of a variable the researcher named, so named variables
    still come first.
    """
    pool, rest = hits[:RERANK_POOL], hits[RERANK_POOL:]
    if len(pool) < 2:
        return hits
    values = await asyncio.to_thread(
        reranker.scores, query, [passage_text(hit) for hit in pool]
    )
    order = sorted(range(len(pool)), key=lambda i: (-values[i], i))
    n = len(order)
    reranked = [replace(pool[i], score=0.5 * (n - rank) / n) for rank, i in enumerate(order)]
    floor = reranked[-1].score or 0.0
    tail = [replace(hit, score=floor * 0.5 ** (k + 1)) for k, hit in enumerate(rest)]
    return reranked + tail
