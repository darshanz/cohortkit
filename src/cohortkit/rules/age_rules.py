"""
Age extraction rules - handles patterns, word numbers, and ranges
"""
import re
from typing import Optional, Union

from cohortkit.resources.loader import load_dictionary, load_resource


class AgeExtractor:
    DEFAULT_PATTERNS = {
        "range_patterns": [
            r"\b(?:aged?|ages?|between)?\s*(?P<low>\d{1,3})\s*(?:-|–|—|to|and)\s*(?P<high>\d{1,3})\s*(?:years?|yrs?|y/o|yo)\b",
        ],
        "minimum_patterns": [
            r"\b(?:age(?:d)?\s*)?(?:(?:≥|⩾|>=|\\?>|at least|older than|over|minimum(?: age)?(?: of)?|from)\s*)(?P<age>\d{1,3})\s*(?:years?|yrs?|y/o|yo)?\b",
            r"\b(?P<age>\d{1,3})\s*(?:years?|yrs?|y/o|yo)\s*(?:or older|and older|or above|and above)\b",
        ],
        "maximum_patterns": [
            r"\b(?:age(?:d)?\s*)?(?:(?:≤|⩽|<=|\\?<|under|younger than|less than|up to|maximum(?: age)?(?: of)?)\s*)(?P<age>\d{1,3})\s*(?:years?|yrs?|y/o|yo)?\b",
            r"\b(?P<age>\d{1,3})\s*(?:years?|yrs?|y/o|yo)\s*(?:or younger|and younger|or below|and below)\b",
        ],
        "fallback_minimum_patterns": [
            r"\b(?:aged?|ages?)\s+(?P<age>\d{1,3})\s*(?:years?|yrs?)\b",
        ],
        "age_context_terms": [
            "age", "aged", "ages", "years old", "years of age", "adult", "adults",
            "minor", "minors", "pediatric", "paediatric", "child", "children",
            "adolescent", "newborn", "infant", "inclusion", "exclusion", "eligible",
            "eligibility", "patient", "patients", "participant", "participants",
        ],
        "noisy_number_terms": [
            "follow-up", "follow up", "week", "month", "day", "hour", "minute",
            "second", "visit", "cycle", "dose", "mg", "ml", "mmhg", "bmi",
            "body mass index", "confidence interval", "p <", "p >", "p =",
            "n=", "n =", "table", "figure",
        ],
        "exclusion_context_terms": [
            "exclusion", "excluded", "not eligible", "ineligible",
        ],
    }
    DEFAULT_WORD_NUMBERS = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "fifty": 50,
        "sixty": 60,
        "seventy": 70,
        "eighty": 80,
        "ninety": 90,
    }

    def __init__(self, max_age_value: int = 120):
        self.max_age_value = max_age_value
        self.patterns = load_dictionary("age_patterns.json", self.DEFAULT_PATTERNS)
        self.word_numbers = load_resource("word_numbers.json", self.DEFAULT_WORD_NUMBERS)
        self.range_res = self._compile_all("range_patterns")
        self.min_res = self._compile_all("minimum_patterns")
        self.max_res = self._compile_all("maximum_patterns")
        self.fallback_min_res = self._compile_all("fallback_minimum_patterns")
        self.age_context_re = self._terms_re(self.patterns.get("age_context_terms", []))
        self.noisy_number_re = self._terms_re(self.patterns.get("noisy_number_terms", []))

    def extract(self, text: str) -> dict:
        """Returns {'min': '45 years', 'max': '75 years'}"""
        text = self._normalize_word_numbers(self._age_relevant_text(text or ""))
        min_candidates = []
        max_candidates = []
        range_min_candidates = []
        range_max_candidates = []

        for match in self._iter_matches(self.range_res, text):
            low = self._valid_age(match.group("low"))
            high = self._valid_age(match.group("high"))
            if low is not None and high is not None and low <= high:
                range_min_candidates.append(low)
                range_max_candidates.append(high)
                min_candidates.append(low)
                max_candidates.append(high)

        for match in self._iter_matches(self.min_res, text):
            age = self._valid_age(match.group("age"))
            if age is not None:
                age = self._adjust_exclusive_lower_bound(text, match, age)
                if self._is_exclusion_context(text, match.start()):
                    max_candidates.append(age)
                else:
                    min_candidates.append(age)

        for match in self._iter_matches(self.max_res, text):
            age = self._valid_age(match.group("age"))
            if age is not None:
                if self._is_exclusion_context(text, match.start()):
                    min_candidates.append(age)
                else:
                    max_candidates.append(age)

        # Common fallback: "patients aged 18 years" often states a lower bound.
        if not min_candidates:
            for match in self._iter_matches(self.fallback_min_res, text):
                age = self._valid_age(match.group("age"))
                if age is not None:
                    min_candidates.append(age)

        if range_min_candidates:
            floor = min(range_min_candidates)
            min_candidates = [age for age in min_candidates if age >= floor]

        return {
            "min": self._format_age(min(min_candidates)) if min_candidates else "Not Specified",
            "max": self._format_age(max(max_candidates)) if max_candidates else "Not Specified",
        }

    def _convert_word_number(self, word: str) -> Optional[int]:
        return self.word_numbers.get((word or "").lower().strip())

    def _valid_age(self, value: Optional[Union[str, int]]) -> Optional[int]:
        if value is None:
            return None
        try:
            age = int(value)
        except (TypeError, ValueError):
            return None
        if 0 <= age <= self.max_age_value:
            return age
        return None

    def _format_age(self, age: int) -> str:
        return f"{age} Years"

    def _is_exclusion_context(self, text: str, start: int) -> bool:
        window = text[max(0, start - 120):start].lower()
        return any(term in window for term in self.patterns.get("exclusion_context_terms", []))

    def _adjust_exclusive_lower_bound(self, text: str, match: re.Match, age: int) -> int:
        window = text[match.start():match.end()].lower()
        if re.search(r"(?:>|\\>|older than|over)\s*" + re.escape(str(age)) + r"\b", window):
            return min(age + 1, self.max_age_value)
        return age

    def _age_relevant_text(self, text: str) -> str:
        chunks = re.split(r"(?<=[.!?])\s+|[\n\r]+|(?<=;)\s+", text)
        relevant = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            if self.age_context_re and not self.age_context_re.search(chunk):
                continue
            if self.noisy_number_re and self.noisy_number_re.search(chunk) and not re.search(r"\b(age|aged|years old|years of age)\b", chunk, re.I):
                continue
            relevant.append(chunk)
        return " ".join(relevant) if relevant else text

    def _compile_all(self, key: str):
        return [re.compile(pattern, re.IGNORECASE) for pattern in self.patterns.get(key, [])]

    def _iter_matches(self, patterns, text: str):
        for pattern in patterns:
            yield from pattern.finditer(text)

    def _terms_re(self, terms):
        if not terms:
            return None
        return re.compile(r"\b(" + "|".join(re.escape(term) for term in terms) + r")\b", re.IGNORECASE)

    def _normalize_word_numbers(self, text: str) -> str:
        normalized = text
        for word, number in sorted(self.word_numbers.items(), key=lambda item: -len(item[0])):
            normalized = re.sub(
                rf"\b{re.escape(word)}\b",
                str(number),
                normalized,
                flags=re.IGNORECASE,
            )
        return normalized
