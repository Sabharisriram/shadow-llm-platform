from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)

# Texts shorter than this threshold carry too little signal for meaningful scores.
_MIN_TEXT_LEN: int = 3


class SemanticScorer:
    """Cosine similarity between sentence embeddings.

    Uses ``all-MiniLM-L6-v2`` from sentence-transformers. The model is loaded
    once at construction time and reused across all calls — do not instantiate
    per request.
    """

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import]

        self._model: SentenceTransformer = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("semantic_scorer_ready", model="all-MiniLM-L6-v2")

    def score(self, text_a: str, text_b: str) -> float:
        """Return cosine similarity in ``[0.0, 1.0]``.

        Returns ``0.0`` for empty or very short inputs where similarity is
        not meaningful rather than propagating a noisy score.
        """
        a = text_a.strip()
        b = text_b.strip()
        if len(a) < _MIN_TEXT_LEN or len(b) < _MIN_TEXT_LEN:
            return 0.0

        # normalize_embeddings=True makes the dot product equal to cosine similarity.
        embeddings = self._model.encode([a, b], normalize_embeddings=True)
        similarity = float(embeddings[0].dot(embeddings[1]))
        # Clamp to [0, 1] to guard against floating-point drift near the boundary.
        return max(0.0, min(1.0, similarity))


class LexicalScorer:
    """Sentence-level BLEU score via nltk.

    BLEU is complementary to semantic similarity: it catches exact lexical
    overlap whereas the semantic scorer captures meaning even when phrasing
    differs substantially.
    """

    def __init__(self) -> None:
        import nltk

        for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
            try:
                nltk.data.find(resource)
            except LookupError:
                package = resource.split("/")[1]
                nltk.download(package, quiet=True)

    def score(self, reference: str, hypothesis: str) -> float:
        """Return BLEU score in ``[0.0, 1.0]``.

        Edge cases handled:
        - Empty or whitespace-only strings → 0.0
        - Reference with a single token → 1-gram BLEU with smoothing
        - Any internal BLEU error → 0.0 (logged at WARNING)
        """
        ref = reference.strip()
        hyp = hypothesis.strip()
        if not ref or not hyp:
            return 0.0

        from nltk.tokenize import word_tokenize
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        ref_tokens = word_tokenize(ref.lower())
        hyp_tokens = word_tokenize(hyp.lower())

        if not ref_tokens or not hyp_tokens:
            return 0.0

        # Cap n-gram order at len(ref_tokens) to avoid zero-count higher-order
        # n-grams that produce misleading scores on very short references.
        max_n = min(4, len(ref_tokens))
        weights = tuple(1.0 / max_n for _ in range(max_n))

        try:
            return float(
                sentence_bleu(
                    [ref_tokens],
                    hyp_tokens,
                    weights=weights,
                    smoothing_function=SmoothingFunction().method1,
                )
            )
        except Exception as exc:
            logger.warning("bleu_score_failed", error=str(exc))
            return 0.0
