import re
from typing import Dict, List, Optional

from cohortkit.resources.loader import load_dictionary


class ConditionExtractor:
    FALLBACK_TERMS = [
        "stroke",
        "pulmonary embolism",
        "hemorrhage",
        "cancer",
        "carcinoma",
        "tumor",
        "tumour",
        "diabetes",
        "hypertension",
        "pneumonia",
        "infection",
        "fracture",
        "ischemia",
        "infarction",
        "hydrocephalus",
    ]

    GENERIC_CONDITIONS = {
        "Cancer",
        "Tumor",
        "Tumour",
        "Neoplasms",
        "Healthy",
        "Healthy Volunteers",
    }
    STOP_CONDITIONS = {
        "Patients",
        "Healthy",
        "Healthy Volunteers",
        "Treatment",
        "Therapy",
        "Diagnosis",
        "Staging",
        "Radiology",
        "Learning",
        "Behavior",
        "Computed Tomography",
        "Magnetic Resonance Imaging",
        "Positron-Emission Tomography",
        "SPECT-CT",
        "FDG PET/CT",
        "PET Imaging",
        "Artificial Intelligence",
        "Deep-Learning",
        "CT Angiography",
        "Coronary Computed Tomography Angiography",
        "Radiomics",
        "Histology",
        "Ultrasonography",
        "Lung",
        "Women (Between 18 to 50 Years Old)",
        "Men",
        "Women",
        "Temperature",
        "Comfort",
        "Patient Safety",
    }

    def __init__(self, dictionary: Optional[Dict] = None, max_conditions: int = 8):
        self.dictionary = dictionary or self._load_dictionary()
        self.entries = self._build_entries(self.dictionary)
        self.max_conditions = max_conditions

    def extract(self, text: str, context: str = "") -> List[str]:
        context_text = (context or "").lower()
        eligibility_text = (text or "").lower()
        haystack = f"{context_text} {eligibility_text}"
        scored = {}

        for canonical, variants in self.entries.items():
            if canonical in self.STOP_CONDITIONS:
                continue
            score = 0
            for variant in variants:
                if len(variant.strip()) < 3:
                    continue
                if self._contains_term(context_text, variant):
                    score += 3
                if self._contains_term(eligibility_text, variant):
                    score += 1
            if score:
                if canonical in self.GENERIC_CONDITIONS:
                    score -= 2
                scored[canonical] = max(score, 0)

        found = [name for name, score in scored.items() if score > 0]
        found = self._drop_generic_substrings(found)
        found = sorted(found, key=lambda name: (-scored.get(name, 0), -len(name), name))

        if not found:
            for term in self.FALLBACK_TERMS:
                if self._contains_term(haystack, term):
                    found.append(term.title())

        return found[: self.max_conditions] or ["Not Specified"]

    def _load_dictionary(self) -> Dict:
        return load_dictionary("conditions.json", {})

    def _build_entries(self, dictionary: Dict) -> Dict[str, List[str]]:
        entries = {}
        for value in dictionary.values():
            canonical = value.get("canonical")
            variants = value.get("variants", [])
            if canonical:
                entries[canonical] = [canonical, *variants]
        return entries

    def _contains_term(self, text: str, term: str) -> bool:
        return bool(re.search(rf"\b{re.escape(term.lower())}\b", text))

    def _drop_generic_substrings(self, conditions: List[str]) -> List[str]:
        kept = []
        low_conditions = {condition: condition.lower() for condition in conditions}
        for condition in conditions:
            low = low_conditions[condition]
            is_subsumed = any(
                condition != other
                and low in low_conditions[other]
                and len(low_conditions[other]) > len(low) + 3
                for other in conditions
            )
            if not is_subsumed:
                kept.append(condition)
        return kept
