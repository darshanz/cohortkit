import re

from cohortkit.resources.loader import load_dictionary


class StudyTypeExtractor:
    DEFAULT_PATTERNS = {
        "default_label": "INTERVENTIONAL",
        "interventional_patterns": [
            r"\brandomi[sz]ed\b",
            r"\bclinical trial\b",
            r"\bcontrolled trial\b",
            r"\bdouble[- ]blind\b",
            r"\bplacebo\b",
            r"\bintervention(?:al)?\b",
            r"\btreatment arm\b",
            r"\bassigned to\b",
        ],
        "observational_patterns": [
            r"\bobservational\b",
            r"\bretrospective\b",
            r"\bprospective cohort\b",
            r"\bcohort stud(?:y|ies)\b",
            r"\bcase[- ]control\b",
            r"\bcross[- ]sectional\b",
            r"\bregistry\b",
            r"\bdatabase\b",
            r"\breviewed medical records\b",
        ],
    }

    def __init__(self, default_label: str = "INTERVENTIONAL"):
        self.patterns = load_dictionary("study_patterns.json", self.DEFAULT_PATTERNS)
        self.default_label = default_label or self.patterns.get("default_label", "INTERVENTIONAL")
        self.interventional_res = self._compile_all("interventional_patterns")
        self.observational_res = self._compile_all("observational_patterns")

    def extract(self, text: str) -> str:
        text = text or ""
        interventional_score = sum(bool(pattern.search(text)) for pattern in self.interventional_res)
        observational_score = sum(bool(pattern.search(text)) for pattern in self.observational_res)

        if interventional_score > observational_score:
            return "INTERVENTIONAL"
        if observational_score > interventional_score:
            return "OBSERVATIONAL"
        if interventional_score:
            return "INTERVENTIONAL"
        return self.default_label

    def _compile_all(self, key: str):
        return [re.compile(pattern, re.IGNORECASE) for pattern in self.patterns.get(key, [])]
