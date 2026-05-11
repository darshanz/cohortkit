import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional


LOGGER = logging.getLogger(__name__)


class LLMFallback:
    def __init__(
        self,
        llm: Any,
        normalize_age: Callable[[object], str],
        normalize_sex: Callable[[object], str],
        normalize_conditions: Callable[[List[str]], List[str]],
        normalize_study_type: Callable[[object], str],
    ):
        self.llm = llm
        self.normalize_age = normalize_age
        self.normalize_sex = normalize_sex
        self.normalize_conditions = normalize_conditions
        self.normalize_study_type = normalize_study_type

    def extract_age(self, text: str) -> Optional[Dict[str, str]]:
        prompt = f"""Extract participant age limits from the text below.
Return ONLY a JSON object like: {{"min": "18 Years", "max": "75 Years"}}
If not found, use "Not Specified".

Text: {text[:800]}

Output:"""

        result = self._complete(prompt, max_tokens=100, label="age")
        data = self._extract_json_object(result or "")
        if not isinstance(data, dict):
            return None
        return {
            "min": self.normalize_age(data.get("min", "Not Specified")),
            "max": self.normalize_age(data.get("max", "Not Specified")),
        }

    def extract_sex(self, text: str) -> Optional[str]:
        prompt = f"""Extract the sex of participants from the text below.
Return ONLY one of: ALL, MALE, FEMALE, Not Specified.

Text: {text[:500]}

Sex:"""

        result = self._complete(prompt, max_tokens=20, label="sex")
        return self.normalize_sex(result) if result else None

    def extract_conditions(self, text: str) -> Optional[List[str]]:
        prompt = f"""Extract all medical conditions from the text below.
Return ONLY a JSON list of condition names.
If no conditions are found, return ["Not Specified"].

Text: {text[:1200]}

Output:"""

        result = self._complete(prompt, max_tokens=200, label="conditions")
        if not result:
            return None

        conditions = self._extract_json_list(result)
        if conditions:
            return self.normalize_conditions(conditions)

        conditions = self._extract_conditions_with_regex(result)
        if conditions:
            return self.normalize_conditions(conditions)

        return ["Not Specified"]

    def extract_study_type(self, text: str) -> Optional[str]:
        prompt = f"""Classify the study type as one of:
INTERVENTIONAL
OBSERVATIONAL
Not Specified

Use INTERVENTIONAL for trials, randomization, treatment arms, assigned interventions, or procedures.
Use OBSERVATIONAL for cohort, case-control, cross-sectional, retrospective, prospective observational, registry, or database studies.

Text: {text[:800]}

Study type:"""

        result = self._complete(prompt, max_tokens=50, label="study type")
        return self.normalize_study_type(result) if result else None

    def extract_eligibility(self, text: str) -> Optional[str]:
        prompt = f"""Extract the complete eligibility criteria from the text below.
Return ONLY the criteria text in well structured format.
Organize the eligibility criteria into two headers 'Inclusion Criteria': and 'Exclusion Criteria:' and list the criteria in each section as bullet points starting with * symbol.
If no criteria are found, return "Not Specified".

Text: {text[:1500]}

Eligibility Criteria:"""

        result = self._complete(prompt, max_tokens=1000, label="eligibility")
        return result.strip() if result and result.strip() else "Not Specified"

    def _complete(self, prompt: str, max_tokens: int, label: str) -> Optional[str]:
        try:
            response = self.llm(prompt, max_tokens=max_tokens, temperature=0.0, echo=False)
            return response["choices"][0]["text"].strip()
        except Exception as exc:
            LOGGER.debug("LLM %s extraction failed: %s", label, exc)
            return None

    def _extract_json_list(self, text: str) -> Optional[List[str]]:
        if not text:
            return None

        text = self._strip_code_fence(text)
        start = text.find("[")
        end = text.rfind("]") + 1
        if start != -1 and end != 0:
            text = text[start:end]

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None

        if not isinstance(parsed, list):
            return None

        cleaned = []
        for item in parsed:
            if isinstance(item, str):
                item = item.strip().replace('"', "").strip('"')
                if item:
                    cleaned.append(item)
        return cleaned if cleaned else ["Not Specified"]

    def _extract_json_object(self, text: str) -> Optional[Dict]:
        if not text:
            return None

        text = self._strip_code_fence(text)
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            return None

        try:
            parsed = json.loads(text[start:end])
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _extract_conditions_with_regex(self, text: str) -> Optional[List[str]]:
        if not text:
            return None

        conditions = []
        conditions.extend(re.findall(r'"([^"]+)"', text))
        conditions.extend(re.findall(r"'([^']+)'", text))
        conditions.extend(re.findall(r"^[\s-]*\*?\s*([a-zA-Z][^,\n]+)", text, re.MULTILINE))

        cleaned = []
        for condition in conditions:
            condition = condition.strip().strip('"').strip("'")
            if not condition or len(condition) <= 2 or condition in cleaned:
                continue
            if condition.lower() not in {"not specified", "none", "null", "empty", "n/a"}:
                cleaned.append(condition)

        return cleaned if cleaned else ["Not Specified"]

    def _strip_code_fence(self, text: str) -> str:
        if "```json" in text:
            return text.split("```json", 1)[1].split("```", 1)[0]
        if "```" in text:
            return text.split("```", 1)[1].split("```", 1)[0]
        return text
