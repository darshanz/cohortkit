import re
from typing import List, Tuple

from cohortkit.parsers.text_processor import clean_text, split_sentences


class EligibilityCriteriaPostProcessor:
    """Convert fallback article prose into compact criteria-like bullets."""

    INCLUSION_RE = re.compile(
        r"\b("
        r"inclu(?:de|ded|sion)|eligible|eligibility|enrolled|recruited|selected|"
        r"required|underwent|diagnosed|confirmed|presented with|patients? with|"
        r"participants? with|subjects? with|aged|years? old|years? of age"
        r")\b",
        re.IGNORECASE,
    )
    EXCLUSION_RE = re.compile(
        r"\b("
        r"exclu(?:de|ded|sion)|without|no history of|absence of|contraindication|"
        r"prior|previous|incomplete|missing|unavailable|refused|not eligible"
        r")\b",
        re.IGNORECASE,
    )
    NOISE_RE = re.compile(
        r"\b("
        r"ethics committee|institutional review board|approved|approval|"
        r"statistical analysis|p value|confidence interval|standard deviation|"
        r"mean age|median age|table|figure|software|version|performed using|"
        r"results showed|we evaluated|we assessed|we compared"
        r")\b",
        re.IGNORECASE,
    )
    HIGH_RECALL_INCLUSION_RE = re.compile(
        r"\b("
        r"study population|cohort consisted|consecutive patients?|"
        r"available (?:clinical|imaging|radiolog(?:y|ic)|patholog(?:y|ic)) data|"
        r"histolog(?:y|ically)? confirmed|patholog(?:y|ically)? confirmed|"
        r"newly diagnosed|treatment[- ]naive|biopsy[- ]proven|"
        r"underwent (?:surgery|resection|biopsy|MRI|CT|PET|ultrasound|imaging)|"
        r"medical records? were reviewed|patients? (?:had|received|underwent)"
        r")\b",
        re.IGNORECASE,
    )
    HIGH_RECALL_EXCLUSION_RE = re.compile(
        r"\b("
        r"lost to follow[- ]up|poor (?:image|imaging) quality|"
        r"insufficient (?:image|imaging|clinical) quality|motion artifacts?|"
        r"unavailable (?:images?|data|records?)|missing (?:clinical|imaging|follow[- ]up) data|"
        r"incomplete (?:clinical|imaging|follow[- ]up) data|previous (?:surgery|treatment|therapy)|"
        r"prior (?:surgery|treatment|therapy|chemotherapy|radiotherapy)|"
        r"history of (?:surgery|treatment|therapy)|metastatic disease|"
        r"secondary malignanc(?:y|ies)"
        r")\b",
        re.IGNORECASE,
    )
    CRITERIA_PREFIX_RE = re.compile(
        r"^\s*(?:the\s+)?(?:main\s+)?(?:inclusion|exclusion|eligibility)\s+criteria\s+"
        r"(?:were|was|included?|comprised|consisted of)\s*[:\-]?\s*",
        re.IGNORECASE,
    )

    def __init__(
        self,
        enabled: bool = False,
        mode: str = "broad",
        min_selected_sentences: int = 2,
        max_bullets_per_section: int = 8,
        max_sentence_chars: int = 360,
    ):
        self.enabled = enabled
        self.mode = (mode or "broad").lower()
        self.min_selected_sentences = min_selected_sentences
        self.max_bullets_per_section = max_bullets_per_section
        self.max_sentence_chars = max_sentence_chars

    def format(self, text: str) -> str:
        if not self.enabled:
            return text
        text = clean_text(text)
        if not text or text == "Not Specified":
            return text
        if self._already_structured(text):
            return text

        inclusion, exclusion = self._extract_sentences(text)
        if self.mode == "high_recall":
            broad_inclusion, broad_exclusion = self._extract_sentences(text, mode="broad")
            inclusion, exclusion = self._choose_sentence_set(
                inclusion,
                exclusion,
                broad_inclusion,
                broad_exclusion,
            )

        if len(inclusion) + len(exclusion) < self.min_selected_sentences:
            return text

        return self._format_parts(inclusion, exclusion)

    def _format_parts(self, inclusion: List[str], exclusion: List[str]) -> str:
        parts = []
        if inclusion:
            parts.append("Inclusion Criteria:")
            parts.extend(f"* {sentence}" for sentence in inclusion[: self.max_bullets_per_section])
        if exclusion:
            if parts:
                parts.append("")
            parts.append("Exclusion Criteria:")
            parts.extend(f"* {sentence}" for sentence in exclusion[: self.max_bullets_per_section])
        return "\n".join(parts).strip()

    def _choose_sentence_set(
        self,
        inclusion: List[str],
        exclusion: List[str],
        broad_inclusion: List[str],
        broad_exclusion: List[str],
    ) -> Tuple[List[str], List[str]]:
        high_count = len(inclusion) + len(exclusion)
        broad_count = len(broad_inclusion) + len(broad_exclusion)

        if broad_count < self.min_selected_sentences:
            return inclusion, exclusion
        if high_count < self.min_selected_sentences:
            return broad_inclusion, broad_exclusion

        high_text = self._format_parts(inclusion, exclusion)
        broad_text = self._format_parts(broad_inclusion, broad_exclusion)
        high_has_both = bool(inclusion and exclusion)
        broad_has_both = bool(broad_inclusion and broad_exclusion)

        if broad_has_both and not high_has_both:
            return broad_inclusion, broad_exclusion
        if high_count > broad_count:
            return broad_inclusion, broad_exclusion
        if len(high_text) > len(broad_text) * 0.90:
            return broad_inclusion, broad_exclusion

        return inclusion, exclusion

    def _extract_sentences(self, text: str, mode: str = "") -> Tuple[List[str], List[str]]:
        inclusion = []
        exclusion = []
        seen = set()
        active_mode = mode or self.mode

        for sentence in self._candidate_sentences(text, mode=active_mode):
            normalized = self._normalize_sentence(sentence, mode=active_mode)
            key = normalized.lower()
            if not normalized or key in seen:
                continue
            seen.add(key)

            if self._is_noise(normalized):
                continue
            include_score = self._score_inclusion(normalized, mode=active_mode)
            exclude_score = self._score_exclusion(normalized, mode=active_mode)
            if max(include_score, exclude_score) <= 0:
                continue

            if exclude_score > include_score:
                exclusion.append(normalized)
            else:
                inclusion.append(normalized)

        return inclusion, exclusion

    def _candidate_sentences(self, text: str, mode: str = "") -> List[str]:
        candidates = []
        active_mode = mode or self.mode
        for sentence in split_sentences(text):
            if active_mode == "high_recall":
                parts = self._split_high_recall_sentence(sentence)
                candidates.extend(part for part in parts if part)
            elif len(sentence) > self.max_sentence_chars and re.search(r";|\s and \s|\s but \s", sentence):
                parts = re.split(r";|\s(?=and patients?\b)|\s(?=but patients?\b)", sentence)
                candidates.extend(part.strip() for part in parts if part.strip())
            else:
                candidates.append(sentence)
        return candidates

    def _split_high_recall_sentence(self, sentence: str) -> List[str]:
        sentence = sentence.strip()
        if not sentence:
            return []

        splitter = (
            r";|"
            r"\s(?=(?:and|but)\s+(?:patients?|participants?|subjects?)\b)|"
            r"\s(?=(?:patients?|participants?|subjects?)\s+(?:were|are)\s+exclud(?:ed|ed from)\b)|"
            r"\s(?=(?:patients?|participants?|subjects?)\s+(?:were|are)\s+includ(?:ed|ed in)\b)|"
            r"\s(?=we\s+(?:included|excluded|enrolled|recruited|selected)\b)"
        )

        should_split = (
            len(sentence) > self.max_sentence_chars
            or self.CRITERIA_PREFIX_RE.search(sentence)
            or self.HIGH_RECALL_EXCLUSION_RE.search(sentence)
        )
        if not should_split:
            return [sentence]

        parts = [part.strip(" ,;:") for part in re.split(splitter, sentence) if part.strip(" ,;:")]
        if len(parts) <= 1:
            return [sentence]
        return parts

    def _score_inclusion(self, sentence: str, mode: str = "") -> int:
        score = 0
        active_mode = mode or self.mode
        if self.INCLUSION_RE.search(sentence):
            score += 2
        if active_mode == "high_recall" and self.HIGH_RECALL_INCLUSION_RE.search(sentence):
            score += 2
        if re.search(r"\b(age|aged|years?|adult|pediatric|paediatric)\b", sentence, re.IGNORECASE):
            score += 1
        if re.search(r"\b(diagnos(?:ed|is)|confirmed|disease|cancer|tumou?r|syndrome)\b", sentence, re.IGNORECASE):
            score += 1
        if re.search(r"\b(MRI|CT|PET|ultrasound|imaging|radiograph|scan)\b", sentence):
            score += 1
        return score

    def _score_exclusion(self, sentence: str, mode: str = "") -> int:
        score = 0
        active_mode = mode or self.mode
        if self.EXCLUSION_RE.search(sentence):
            score += 3
        if active_mode == "high_recall" and self.HIGH_RECALL_EXCLUSION_RE.search(sentence):
            score += 3
        if re.search(r"\b(pregnan(?:t|cy)|contraindication|incomplete|missing|unavailable)\b", sentence, re.IGNORECASE):
            score += 1
        return score

    def _is_noise(self, sentence: str) -> bool:
        if len(sentence) < 35:
            return True
        if self.NOISE_RE.search(sentence):
            return True
        if re.search(r"\b(n\s*=\s*\d+|mean\s*\+/-|median\s*\(|interquartile)\b", sentence, re.IGNORECASE):
            return True
        return False

    def _already_structured(self, text: str) -> bool:
        return bool(
            re.search(r"\b(inclusion|exclusion) criteria\b", text, re.IGNORECASE)
            and re.search(r"(^|\n|\s)\*", text)
        )

    def _normalize_sentence(self, sentence: str, mode: str = "") -> str:
        sentence = clean_text(sentence)
        active_mode = mode or self.mode
        if active_mode == "high_recall":
            sentence = self.CRITERIA_PREFIX_RE.sub("", sentence)
        sentence = sentence.strip(" ;,:")
        return sentence[: self.max_sentence_chars].strip()
