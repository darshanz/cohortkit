import logging
import re
from pathlib import Path
from typing import Optional, Tuple

LOGGER = logging.getLogger(__name__)


class StudyTypeClassifier:
    def __init__(self, model_path: Optional[Path] = None, min_confidence: float = 0.75):
        self.model_path = Path(model_path) if model_path else None
        self.min_confidence = min_confidence
        self.artifact = None
        if self.model_path:
            self.load(self.model_path)

    @property
    def available(self) -> bool:
        return self.artifact is not None

    def load(self, model_path: Path) -> None:
        if not model_path.exists():
            LOGGER.warning("Study type classifier not found at %s.", model_path)
            return
        try:
            import joblib

            self.artifact = joblib.load(model_path)
            LOGGER.info("Study type classifier loaded from %s", model_path)
        except Exception as exc:
            LOGGER.warning("Failed to load study type classifier from %s: %s", model_path, exc)
            self.artifact = None

    def predict(self, text: str) -> Tuple[str, float]:
        if not self.available:
            return "Not Specified", 0.0

        pipeline = self.artifact["pipeline"]
        label_map = self.artifact.get("id_to_label", {})
        normalized = self.normalize_text(text)
        probabilities = pipeline.predict_proba([normalized])[0]
        best_index = int(probabilities.argmax())
        label = label_map.get(best_index) or pipeline.classes_[best_index]
        return str(label), float(probabilities[best_index])

    def confident_prediction(self, text: str) -> Tuple[str, float]:
        label, confidence = self.predict(text)
        if confidence < self.min_confidence:
            return "Not Specified", confidence
        return label, confidence

    @staticmethod
    def article_text(parsed) -> str:
        return StudyTypeClassifier.normalize_text(
            " ".join(
                [
                    parsed.title or "",
                    parsed.abstract or "",
                    " ".join(parsed.keywords or []),
                    parsed.methods_text or "",
                    parsed.eligibility_text or "",
                ]
            )[:6000]
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "").lower()).strip()
