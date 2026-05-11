import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from cohortkit.parsers.nxml_parser import TextCandidate

LOGGER = logging.getLogger(__name__)


@dataclass
class EligibilityChunk:
    order: int
    title: str
    text: str
    rule_score: float = 0.0


class SemanticEligibilitySelector:
    DEFAULT_QUERIES = (
        "inclusion criteria exclusion criteria eligible participants",
        "patients were eligible included excluded study population",
        "participant eligibility age sex diagnosis disease criteria",
        "enrolled recruited patients inclusion exclusion criteria",
        "study population participants subjects inclusion exclusion",
    )

    def __init__(
        self,
        enabled: bool = False,
        model_path: Optional[Path] = None,
        top_k: int = 5,
        min_score: float = 0.25,
        fallback_min_score: float = 0.08,
        max_candidates: int = 80,
        max_text_chars: int = 4000,
        rule_score_weight: float = 0.05,
        fallback_tfidf: bool = True,
        queries: Optional[Iterable[str]] = None,
    ):
        self.enabled = enabled
        self.model_path = Path(model_path) if model_path else None
        self.top_k = top_k
        self.min_score = min_score
        self.fallback_min_score = fallback_min_score
        self.max_candidates = max_candidates
        self.max_text_chars = max_text_chars
        self.rule_score_weight = rule_score_weight
        self.fallback_tfidf = fallback_tfidf
        self.queries = list(queries or self.DEFAULT_QUERIES)
        self.model = None

        if self.enabled:
            self._load_model()

    @property
    def available(self) -> bool:
        return self.enabled and (self.model is not None or self.fallback_tfidf)

    def select(self, parsed) -> str:
        if not self.available:
            return ""

        chunks = self._build_chunks(parsed)
        if not chunks:
            return ""

        try:
            similarities = self._similarities([self._chunk_text(chunk) for chunk in chunks])
        except Exception as exc:
            LOGGER.debug("Eligibility selection failed for PMC%s: %s", parsed.pmcid, exc)
            return ""

        scored = []
        for chunk, similarity in zip(chunks, similarities):
            score = float(similarity) + self.rule_score_weight * min(max(chunk.rule_score, 0.0) / 10.0, 1.0)
            scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].order))
        if not scored or scored[0][0] < self._score_threshold():
            return ""

        selected = [chunk for _, chunk in scored[: self.top_k]]
        selected.sort(key=lambda chunk: chunk.order)
        return self._join_chunks(selected)

    def _load_model(self) -> None:
        if not self.model_path or not self.model_path.exists():
            if self.fallback_tfidf:
                LOGGER.info(
                    "Semantic eligibility model not found at %s; using TF-IDF fallback.",
                    self.model_path,
                )
            else:
                LOGGER.warning("Semantic eligibility model not found at %s.", self.model_path)
            return
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(str(self.model_path))
            LOGGER.info("Semantic eligibility model loaded from %s", self.model_path)
        except ImportError:
            if self.fallback_tfidf:
                LOGGER.info("sentence-transformers is not installed; using TF-IDF fallback.")
            else:
                LOGGER.warning("sentence-transformers is not installed. Semantic eligibility disabled.")
        except Exception as exc:
            LOGGER.warning("Failed to load semantic eligibility model from %s: %s", self.model_path, exc)
            self.model = None

    def _score_threshold(self) -> float:
        if self.model is None and self.fallback_tfidf:
            return self.fallback_min_score
        return self.min_score

    def _similarities(self, chunk_texts: List[str]) -> np.ndarray:
        if not chunk_texts:
            return np.array([])
        if self.model is not None:
            return self._embedding_similarities(chunk_texts)
        return self._tfidf_similarities(chunk_texts)

    def _embedding_similarities(self, chunk_texts: List[str]) -> np.ndarray:
        query_embeddings = self.model.encode(
            self.queries,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        chunk_embeddings = self.model.encode(
            chunk_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.matmul(chunk_embeddings, query_embeddings.T).max(axis=1)

    def _tfidf_similarities(self, chunk_texts: List[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            stop_words="english",
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform([*self.queries, *chunk_texts])
        query_matrix = matrix[: len(self.queries)]
        chunk_matrix = matrix[len(self.queries):]
        scores = chunk_matrix @ query_matrix.T
        return scores.toarray().max(axis=1)

    def _build_chunks(self, parsed) -> List[EligibilityChunk]:
        chunks = self._chunks_from_candidates(parsed.eligibility_candidates)
        if len(chunks) < 5:
            chunks.extend(self._chunks_from_sections(parsed, start_order=len(chunks)))
        return self._dedupe_chunks(chunks)[: self.max_candidates]

    def _chunks_from_candidates(self, candidates: List[TextCandidate]) -> List[EligibilityChunk]:
        chunks = []
        for candidate in candidates or []:
            text = self._clean(candidate.text)
            if len(text) < 30:
                continue
            chunks.append(
                EligibilityChunk(
                    order=candidate.order,
                    title=self._clean(candidate.title),
                    text=text[:1200],
                    rule_score=candidate.score,
                )
            )
        return chunks

    def _chunks_from_sections(self, parsed, start_order: int) -> List[EligibilityChunk]:
        chunks = []
        order = start_order
        for section in parsed.sections or []:
            title = self._clean(section.title)
            text = self._clean(section.text)
            if len(text) < 60:
                continue
            if not self._looks_relevant(title, text):
                continue
            for part in self._split_text(text, max_chars=900):
                chunks.append(EligibilityChunk(order=order, title=title, text=part, rule_score=0.0))
                order += 1
        return chunks

    def _looks_relevant(self, title: str, text: str) -> bool:
        haystack = f"{title} {text[:1000]}".lower()
        return bool(
            re.search(
                r"\b(method|patient|participant|subject|population|eligible|eligibility|"
                r"inclusion|exclusion|enrolled|recruited|cohort)\b",
                haystack,
            )
        )

    def _split_text(self, text: str, max_chars: int) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks = []
        current = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            joined = " ".join([*current, sentence]).strip()
            if len(joined) > max_chars and current:
                chunks.append(" ".join(current))
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _dedupe_chunks(self, chunks: List[EligibilityChunk]) -> List[EligibilityChunk]:
        kept = []
        seen = set()
        for chunk in chunks:
            key = self._clean(chunk.text[:180]).lower()
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(chunk)
        return kept

    def _chunk_text(self, chunk: EligibilityChunk) -> str:
        if chunk.title:
            return f"{chunk.title}: {chunk.text}"
        return chunk.text

    def _join_chunks(self, chunks: List[EligibilityChunk]) -> str:
        parts = []
        for chunk in chunks:
            if chunk.title:
                parts.append(f"{chunk.title}: {chunk.text}")
            else:
                parts.append(chunk.text)
            joined = self._clean(" ".join(parts))
            if len(joined) >= self.max_text_chars:
                return joined[: self.max_text_chars]
        return self._clean(" ".join(parts))

    def _clean(self, value: object) -> str:
        return re.sub(r"\s+", " ", str(value or "").replace("\xa0", " ")).strip()
