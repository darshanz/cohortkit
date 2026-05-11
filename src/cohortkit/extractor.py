import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml

from cohortkit.models.llm_fallback import LLMFallback
from cohortkit.models.study_type_classifier import StudyTypeClassifier
from cohortkit.parsers.nxml_parser import NXMLParser
from cohortkit.resources.registry_lookup import RegistryCriteriaStore
from cohortkit.rules.age_rules import AgeExtractor
from cohortkit.rules.condition_rules import ConditionExtractor
from cohortkit.rules.eligibility_postprocess import EligibilityCriteriaPostProcessor
from cohortkit.rules.sex_rules import SexExtractor
from cohortkit.rules.study_type_rules import StudyTypeExtractor
from cohortkit.selection.semantic_eligibility import SemanticEligibilitySelector
from cohortkit.utils.constants import DEFAULT_OUTPUT_FORMAT

LOGGER = logging.getLogger(__name__)


class CohortCriteriaExtractor:
    BASIC_SCIENCE_PATTERNS = (
        r"\bc57bl/6j\b",
        r"\bbalb/c\b",
        r"\bsprague[- ]dawley\b",
        r"\bwistar\b",
        r"\b(mouse|mice|murine|rat|rats|rodent|rodents)\b",
        r"\bcell culture\b",
        r"\bin vitro\b",
        r"\bwestern blot\b",
        r"\bimmunohistochemistry\b",
        r"\bimmunocytochemistry\b",
        r"\bsciatic nerve crush\b",
        r"\bdorsal root ganglia\b",
        r"\bdrg neurons?\b",
        r"\beuthani[sz]ed\b",
        r"\bhind limbs?\b",
    )
    HUMAN_COHORT_PATTERNS = (
        r"\bpatients?\b",
        r"\bparticipants?\b",
        r"\bsubjects?\b",
        r"\bvolunteers?\b",
        r"\benrolled\b",
        r"\brecruited\b",
        r"\binformed consent\b",
        r"\binclusion criteria\b",
        r"\bexclusion criteria\b",
        r"\beligibility criteria\b",
        r"\brandomi[sz]ed\b",
        r"\bplacebo\b",
        r"\bclinical trial\b",
        r"\binstitutional review board\b",
        r"\bethics committee\b",
    )

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        self.config_path = Path(config_path).resolve() if config_path else None
        self.config = self._load_config(config_path)
        self.parser = NXMLParser()
        age_config = self.config.get("age", {})
        registry_config = self.config.get("registry", {})
        semantic_eligibility_config = self.config.get("semantic_eligibility", {})
        eligibility_postprocess_config = self.config.get("eligibility_postprocess", {})
        study_type_classifier_config = self.config.get("study_type_classifier", {})
        llm_config = self.config.get("llm", {})

        self.age_extractor = AgeExtractor(max_age_value=age_config.get("max_age_value", 120))
        self.sex_extractor = SexExtractor()
        self.condition_extractor = ConditionExtractor()
        self.study_type_extractor = StudyTypeExtractor()
        self.eligibility_postprocessor = EligibilityCriteriaPostProcessor(
            enabled=eligibility_postprocess_config.get("enabled", False),
            mode=eligibility_postprocess_config.get("mode", "broad"),
            min_selected_sentences=eligibility_postprocess_config.get("min_selected_sentences", 2),
            max_bullets_per_section=eligibility_postprocess_config.get("max_bullets_per_section", 8),
            max_sentence_chars=eligibility_postprocess_config.get("max_sentence_chars", 360),
        )
        self.registry_store = RegistryCriteriaStore(
            self._resolve_config_path(registry_config.get("criteria_path")),
            enable_pmid_reference_lookup=registry_config.get("enable_pmid_reference_lookup", True),
            enable_doi_reference_lookup=registry_config.get("enable_doi_reference_lookup", True),
            allow_background_reference_lookup=registry_config.get("allow_background_reference_lookup", False),
            pmid_reference_min_score=registry_config.get("pmid_reference_min_score", 0.88),
            pmid_reference_min_gap=registry_config.get("pmid_reference_min_gap", 0.03),
            background_reference_min_score=registry_config.get("background_reference_min_score", 0.97),
            background_reference_min_title_similarity=registry_config.get(
                "background_reference_min_title_similarity",
                0.60,
            ),
            doi_background_reference_min_score=registry_config.get("doi_background_reference_min_score"),
            doi_background_reference_min_title_similarity=registry_config.get(
                "doi_background_reference_min_title_similarity"
            ),
            pmid_background_reference_min_score=registry_config.get("pmid_background_reference_min_score"),
            pmid_background_reference_min_title_similarity=registry_config.get(
                "pmid_background_reference_min_title_similarity"
            ),
            enable_title_lookup=registry_config.get("enable_title_lookup", False),
            title_lookup_min_similarity=registry_config.get("title_lookup_min_similarity", 0.78),
            title_lookup_min_gap=registry_config.get("title_lookup_min_gap", 0.08),
            title_lookup_max_candidates=registry_config.get("title_lookup_max_candidates", 60),
            enable_metadata_lookup=registry_config.get("enable_metadata_lookup", False),
            metadata_lookup_min_score=registry_config.get("metadata_lookup_min_score", 0.72),
            metadata_lookup_min_gap=registry_config.get("metadata_lookup_min_gap", 0.08),
            metadata_lookup_max_candidates=registry_config.get("metadata_lookup_max_candidates", 80),
        )
        self.semantic_eligibility = SemanticEligibilitySelector(
            enabled=semantic_eligibility_config.get("enabled", False),
            model_path=self._resolve_config_path(semantic_eligibility_config.get("model_path")),
            top_k=semantic_eligibility_config.get("top_k", 5),
            min_score=semantic_eligibility_config.get("min_score", 0.25),
            fallback_min_score=semantic_eligibility_config.get("fallback_min_score", 0.08),
            max_candidates=semantic_eligibility_config.get("max_candidates", 80),
            max_text_chars=semantic_eligibility_config.get("max_text_chars", 4000),
            rule_score_weight=semantic_eligibility_config.get("rule_score_weight", 0.05),
            fallback_tfidf=semantic_eligibility_config.get("fallback_tfidf", True),
            queries=semantic_eligibility_config.get("queries"),
        )
        self.study_type_classifier_enabled = study_type_classifier_config.get("enabled", False)
        self.study_type_classifier_override_registry = study_type_classifier_config.get(
            "override_registry",
            False,
        )
        self.study_type_classifier = None
        if self.study_type_classifier_enabled:
            self.study_type_classifier = StudyTypeClassifier(
                model_path=self._resolve_config_path(study_type_classifier_config.get("model_path")),
                min_confidence=study_type_classifier_config.get("min_confidence", 0.75),
            )

        self.llm = None
        if llm_config.get("enabled", False):
            self._init_llm(llm_config)
        self.llm_fallback = self._build_llm_fallback()

    def _init_llm(self, llm_config: Dict):
        model_path = self._resolve_config_path(llm_config.get("model_path"))
        if not model_path:
            LOGGER.warning("LLM is enabled, but no model_path was provided.")
            return
        if not model_path.exists():
            LOGGER.warning("LLM model not found at %s. LLM fallback disabled.", model_path)
            return

        try:
            from llama_cpp import Llama

            self.llm = Llama(
                model_path=str(model_path),
                n_ctx=llm_config.get("n_ctx", 2048),
                n_threads=llm_config.get("n_threads", 4),
                n_gpu_layers=llm_config.get("n_gpu_layers", 0),
                verbose=llm_config.get("verbose", False),
                use_mlock=False,
                embedding=False,
            )
            LOGGER.info("LLM loaded from %s", model_path)
        except ImportError:
            LOGGER.warning("llama-cpp-python is not installed. LLM fallback disabled.")
        except Exception as exc:
            LOGGER.warning("Failed to load LLM from %s: %s", model_path, exc)
            self.llm = None

    def _build_llm_fallback(self) -> Optional[LLMFallback]:
        if not self.llm:
            return None
        return LLMFallback(
            llm=self.llm,
            normalize_age=self._normalize_age_value,
            normalize_sex=self._normalize_sex,
            normalize_conditions=self._normalize_conditions,
            normalize_study_type=self._normalize_study_type,
        )

    def extract_from_file(self, nxml_path: Union[str, Path]) -> Dict[str, object]:
        parsed = self.parser.parse(nxml_path)

        registry_record = self.registry_store.find_record(
            pmcid=parsed.pmcid,
            trial_ids=parsed.trial_ids,
            pmids=parsed.pmids,
            dois=parsed.dois,
            article_title=parsed.title,
            article_text=" ".join([parsed.abstract, " ".join(parsed.keywords)]),
        )
        eligibility_text = (
            registry_record.eligibility_criteria
            if registry_record and registry_record.eligibility_criteria
            else parsed.eligibility_text
        )
        if not registry_record:
            semantic_text = self.semantic_eligibility.select(parsed)
            if semantic_text:
                eligibility_text = semantic_text
        source_text = eligibility_text if eligibility_text != "Not Specified" else parsed.full_text
        context = " ".join([parsed.title, parsed.abstract, " ".join(parsed.keywords)])

        ages = self.age_extractor.extract(source_text)
        skip_llm_age = self._should_skip_llm_age_fallback(
            parsed=parsed,
            registry_record=registry_record,
            source_text=source_text,
        )
        if not skip_llm_age and self._should_use_llm_fallback(ages, ["min", "max"]):
            llm_ages = self.llm_fallback.extract_age(source_text)
            if llm_ages:
                ages = {**ages, **llm_ages}

        sex = self.sex_extractor.extract(source_text)
        if sex == "Not Specified" and self.llm_fallback:
            llm_sex = self.llm_fallback.extract_sex(source_text)
            if llm_sex and llm_sex != "Not Specified":
                sex = llm_sex

        conditions = self.condition_extractor.extract(source_text, context=context)
        if self._should_use_llm_fallback_for_conditions(conditions):
            llm_conditions = self.llm_fallback.extract_conditions(source_text)
            if llm_conditions and len(llm_conditions) > 0:
                conditions = llm_conditions

        study_type = self.study_type_extractor.extract(" ".join([parsed.title, parsed.abstract, parsed.methods_text]))
        study_type = self._apply_study_type_classifier(parsed, registry_record, study_type)
        if study_type == "Not Specified" and self.llm_fallback:
            llm_study_type = self.llm_fallback.extract_study_type(parsed.abstract + " " + parsed.methods_text)
            if llm_study_type and llm_study_type != "Not Specified":
                study_type = llm_study_type

        eligibility_criteria = eligibility_text or DEFAULT_OUTPUT_FORMAT["eligibility_criteria"]
        if eligibility_criteria == "Not Specified" and self.llm_fallback:
            llm_criteria = self.llm_fallback.extract_eligibility(source_text)
            if llm_criteria and llm_criteria != "Not Specified":
                eligibility_criteria = llm_criteria
        if not registry_record:
            eligibility_criteria = self.eligibility_postprocessor.format(eligibility_criteria)

        if registry_record:
            if registry_record.minimum_age:
                ages["min"] = registry_record.minimum_age
            if registry_record.maximum_age:
                ages["max"] = registry_record.maximum_age
            if registry_record.sex:
                sex = registry_record.sex
            if registry_record.conditions:
                conditions = registry_record.conditions
            if registry_record.study_type:
                study_type = registry_record.study_type

        return {
            "pmcids": parsed.pmcid,
            "conditions": json.dumps(self._normalize_conditions(conditions)),
            "study_type": self._normalize_study_type(study_type),
            "sex": self._normalize_sex(sex),
            "minimum_age": self._normalize_age_value(ages["min"]),
            "maximum_age": self._normalize_age_value(ages["max"]),
            "eligibility_criteria": eligibility_criteria,
        }

    def _should_use_llm_fallback(self, result: Dict, keys: List[str]) -> bool:
        if not self.llm_fallback:
            return False
        return all(result.get(key, "Not Specified") == "Not Specified" for key in keys)

    def _should_use_llm_fallback_for_conditions(self, conditions: List[str]) -> bool:
        if not self.llm_fallback:
            return False
        return not conditions or conditions == ["Not Specified"]

    def _should_skip_llm_age_fallback(self, parsed, registry_record, source_text: str) -> bool:
        if registry_record or parsed.trial_ids:
            return False

        text = " ".join([parsed.title, parsed.abstract, source_text or ""]).lower()
        basic_science_hits = self._count_pattern_hits(text, self.BASIC_SCIENCE_PATTERNS)
        human_cohort_hits = self._count_pattern_hits(source_text.lower(), self.HUMAN_COHORT_PATTERNS)

        return basic_science_hits >= 2 and human_cohort_hits == 0

    def _count_pattern_hits(self, text: str, patterns) -> int:
        return sum(1 for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE))

    def _apply_study_type_classifier(self, parsed, registry_record, current: str) -> str:
        if (
            not self.study_type_classifier_enabled
            or not self.study_type_classifier
            or not self.study_type_classifier.available
        ):
            return current
        if registry_record and registry_record.study_type and not self.study_type_classifier_override_registry:
            return current

        text = StudyTypeClassifier.article_text(parsed)
        label, confidence = self.study_type_classifier.confident_prediction(text)
        if label == "Not Specified":
            LOGGER.debug(
                "Study type classifier below threshold for PMC%s: %.3f",
                parsed.pmcid,
                confidence,
            )
            return current
        LOGGER.debug(
            "Study type classifier selected %s for PMC%s with confidence %.3f",
            label,
            parsed.pmcid,
            confidence,
        )
        return label

    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict:
        if not config_path:
            return {}
        path = Path(config_path)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _resolve_config_path(self, value: Optional[str]) -> Optional[Path]:
        if not value:
            return None
        path = Path(value)
        if path.is_absolute() or not self.config_path:
            return path
        return self.config_path.parent / path

    def _normalize_conditions(self, conditions: List[str]) -> List[str]:
        cleaned = []
        for condition in conditions or []:
            condition = re.sub(r"\s+", " ", str(condition or "")).strip()
            if not condition:
                continue
            if condition.lower() in {"none", "null", "empty", "n/a", "not specified"}:
                continue
            if condition not in cleaned:
                cleaned.append(condition)
        return cleaned or ["Not Specified"]

    def _normalize_study_type(self, value: object) -> str:
        text = str(value or "").upper()
        if "INTERVENTIONAL" in text:
            return "INTERVENTIONAL"
        if "OBSERVATIONAL" in text:
            return "OBSERVATIONAL"
        if any(term in text for term in ["RANDOMIZED", "RANDOMISED", "TRIAL", "TREATMENT ARM", "INTERVENTION"]):
            return "INTERVENTIONAL"
        if any(term in text for term in ["COHORT", "CASE-CONTROL", "CROSS-SECTIONAL", "RETROSPECTIVE", "REGISTRY", "DATABASE"]):
            return "OBSERVATIONAL"
        return "Not Specified"

    def _normalize_sex(self, value: object) -> str:
        text = str(value or "").strip().upper()
        if text in {"ALL", "BOTH", "ANY", "MALE AND FEMALE", "FEMALE AND MALE"}:
            return "ALL"
        if text in {"MALE", "MEN", "MAN", "M"}:
            return "MALE"
        if text in {"FEMALE", "WOMEN", "WOMAN", "F"}:
            return "FEMALE"
        return "Not Specified"

    def _normalize_age_value(self, value: object) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if not text or text.lower() in {"none", "null", "empty", "n/a", "not specified"}:
            return "Not Specified"

        number = re.search(r"\d+(?:\.\d+)?", text)
        if not number:
            return "Not Specified"
        unit_patterns = [
            (r"\b(hour|hours|hr|hrs)\b", "Hours"),
            (r"\b(day|days)\b", "Days"),
            (r"\b(week|weeks)\b", "Weeks"),
            (r"\b(month|months)\b", "Months"),
            (r"\b(year|years|yr|yrs)\b", "Years"),
        ]
        unit = "Years"
        for pattern, label in unit_patterns:
            if re.search(pattern, text, flags=re.IGNORECASE):
                unit = label
                break
        try:
            if float(number.group(0)) == 1:
                unit = unit.rstrip("s")
        except ValueError:
            pass
        return f"{number.group(0)} {unit}"
