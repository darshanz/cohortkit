import re

from cohortkit.resources.loader import load_dictionary


class SexExtractor:
    DEFAULT_PATTERNS = {
        "female_patterns": [r"\b(female|females|women|woman|girls|girl)\b"],
        "male_patterns": [r"\b(male|males|men|man|boys|boy)\b"],
        "all_patterns": [
            r"\b(all sexes|both sexes|male and female|female and male|men and women|women and men|all genders|both genders)\b",
        ],
        "female_exclusion_patterns": [
            r"\b(exclud\w+|not eligible|without)\b.{0,80}\b(pregnan\w+|lactating|breast[- ]feeding)\b",
        ],
    }

    def __init__(self):
        self.patterns = load_dictionary("sex_patterns.json", self.DEFAULT_PATTERNS)
        self.female_res = self._compile_all("female_patterns")
        self.male_res = self._compile_all("male_patterns")
        self.all_res = self._compile_all("all_patterns")
        self.female_exclusion_res = self._compile_all("female_exclusion_patterns")

    def extract(self, text: str) -> str:
        text = text or ""
        if self._any_match(self.all_res, text):
            return "ALL"

        female = self._any_match(self.female_res, text)
        male = self._any_match(self.male_res, text)

        # Pregnancy/lactation exclusions are common in all-sex studies.
        if female and not male and self._any_match(self.female_exclusion_res, text):
            return "ALL"

        if female and male:
            return "ALL"
        if female:
            return "FEMALE"
        if male:
            return "MALE"
        return "ALL"

    def _compile_all(self, key: str):
        return [re.compile(pattern, re.IGNORECASE) for pattern in self.patterns.get(key, [])]

    def _any_match(self, patterns, text: str) -> bool:
        return any(pattern.search(text) for pattern in patterns)
