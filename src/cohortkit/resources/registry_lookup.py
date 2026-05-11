import csv
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union


@dataclass
class RegistryRecord:
    nct_id: str = ""
    pmcid: str = ""
    eligibility_criteria: str = ""
    conditions: List[str] = field(default_factory=list)
    study_type: str = ""
    sex: str = ""
    minimum_age: str = ""
    maximum_age: str = ""
    match_method: str = ""
    match_score: float = 0.0


class RegistryCriteriaStore:
    """Local lookup table for trial-registry eligibility criteria."""

    ID_COLUMNS = ("nct_id", "trial_id", "registry_id", "id", "NCTId", "NCT ID")
    PMCID_COLUMNS = ("pmcid", "pmcids", "source_pmcid", "PMC", "pmcid_id")
    CONDITION_COLUMNS = ("conditions", "condition", "Conditions")
    STUDY_TYPE_COLUMNS = ("study_type", "StudyType", "studyType")
    SEX_COLUMNS = ("sex", "Sex", "gender", "Gender")
    MIN_AGE_COLUMNS = ("minimum_age", "MinimumAge", "min_age", "minimumAge")
    MAX_AGE_COLUMNS = ("maximum_age", "MaximumAge", "max_age", "maximumAge")
    MATCH_METHOD_COLUMNS = ("match_method", "method", "source")
    MATCH_SCORE_COLUMNS = ("match_score", "score", "confidence")
    CRITERIA_COLUMNS = (
        "eligibility_criteria",
        "criteria",
        "eligibility",
        "EligibilityCriteria",
        "inclusion_exclusion",
    )
    INCLUSION_COLUMNS = ("inclusion_criteria", "inclusion", "InclusionCriteria")
    EXCLUSION_COLUMNS = ("exclusion_criteria", "exclusion", "ExclusionCriteria")

    def __init__(
        self,
        path: Optional[Union[str, Path]] = None,
        enable_pmid_reference_lookup: bool = True,
        enable_doi_reference_lookup: bool = True,
        allow_background_reference_lookup: bool = False,
        pmid_reference_min_score: float = 0.88,
        pmid_reference_min_gap: float = 0.03,
        background_reference_min_score: float = 0.97,
        background_reference_min_title_similarity: float = 0.60,
        doi_background_reference_min_score: Optional[float] = None,
        doi_background_reference_min_title_similarity: Optional[float] = None,
        pmid_background_reference_min_score: Optional[float] = None,
        pmid_background_reference_min_title_similarity: Optional[float] = None,
        enable_title_lookup: bool = False,
        title_lookup_min_similarity: float = 0.78,
        title_lookup_min_gap: float = 0.08,
        title_lookup_max_candidates: int = 60,
        enable_metadata_lookup: bool = False,
        metadata_lookup_min_score: float = 0.72,
        metadata_lookup_min_gap: float = 0.08,
        metadata_lookup_max_candidates: int = 80,
    ):
        self.criteria_by_trial_id: Dict[str, str] = {}
        self.records_by_trial_id: Dict[str, RegistryRecord] = {}
        self.records_by_pmcid: Dict[str, RegistryRecord] = {}
        self.sqlite_path: Optional[Path] = None
        self._sqlite_connection: Optional[sqlite3.Connection] = None
        self.enable_pmid_reference_lookup = enable_pmid_reference_lookup
        self.enable_doi_reference_lookup = enable_doi_reference_lookup
        self.allow_background_reference_lookup = allow_background_reference_lookup
        self.pmid_reference_min_score = pmid_reference_min_score
        self.pmid_reference_min_gap = pmid_reference_min_gap
        self.background_reference_min_score = background_reference_min_score
        self.background_reference_min_title_similarity = background_reference_min_title_similarity
        self.doi_background_reference_min_score = (
            doi_background_reference_min_score
            if doi_background_reference_min_score is not None
            else background_reference_min_score
        )
        self.doi_background_reference_min_title_similarity = (
            doi_background_reference_min_title_similarity
            if doi_background_reference_min_title_similarity is not None
            else background_reference_min_title_similarity
        )
        self.pmid_background_reference_min_score = (
            pmid_background_reference_min_score
            if pmid_background_reference_min_score is not None
            else background_reference_min_score
        )
        self.pmid_background_reference_min_title_similarity = (
            pmid_background_reference_min_title_similarity
            if pmid_background_reference_min_title_similarity is not None
            else background_reference_min_title_similarity
        )
        self.enable_title_lookup = enable_title_lookup
        self.title_lookup_min_similarity = title_lookup_min_similarity
        self.title_lookup_min_gap = title_lookup_min_gap
        self.title_lookup_max_candidates = title_lookup_max_candidates
        self.enable_metadata_lookup = enable_metadata_lookup
        self.metadata_lookup_min_score = metadata_lookup_min_score
        self.metadata_lookup_min_gap = metadata_lookup_min_gap
        self.metadata_lookup_max_candidates = metadata_lookup_max_candidates
        if path:
            self.load(path)

    def load(self, path: Union[str, Path]) -> None:
        path = Path(path)
        if not path.exists():
            return
        if path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
            self.sqlite_path = path
            return
        if path.suffix.lower() == ".json":
            self._load_json(path)
        else:
            self._load_csv(path)

    def find_first(self, trial_ids: Iterable[str]) -> str:
        record = self.find_first_record(trial_ids)
        return record.eligibility_criteria if record else ""

    def find_first_record(self, trial_ids: Iterable[str]) -> Optional[RegistryRecord]:
        return self.find_record(trial_ids=trial_ids)

    def find_record(
        self,
        pmcid: Optional[str] = None,
        trial_ids: Optional[Iterable[str]] = None,
        pmids: Optional[Iterable[str]] = None,
        dois: Optional[Iterable[str]] = None,
        article_title: str = "",
        article_text: str = "",
    ) -> Optional[RegistryRecord]:
        """Return the best registry record for an article.

        Explicit trial IDs are preferred because they are the strongest link.
        PMID publication links from AACT are used next, but only for strong
        registry reference types such as RESULT and DERIVED. A PMID can also
        appear as a BACKGROUND citation in unrelated trials, so those looser
        links are intentionally ignored here.
        A PMCID-level record is used as a fallback for papers where the NXML
        does not expose an NCT identifier but the cache builder inferred a
        registry match automatically.
        """
        for trial_id in trial_ids or []:
            normalized = self._normalize_trial_id(trial_id)
            record = self.records_by_trial_id.get(normalized)
            if record:
                return record
            criteria = self.criteria_by_trial_id.get(normalized)
            if criteria:
                return RegistryRecord(nct_id=normalized, eligibility_criteria=criteria)
            record = self._find_sqlite_record(normalized)
            if record:
                return record

        reference_record = self._find_sqlite_reference_record(pmids or [], dois or [], article_title)
        if reference_record:
            return reference_record

        title_record = self._find_sqlite_title_record(article_title)
        if title_record:
            return title_record

        metadata_record = self._find_sqlite_metadata_record(article_title, article_text)
        if metadata_record:
            return metadata_record

        normalized_pmcid = self._normalize_pmcid(pmcid)
        if normalized_pmcid:
            return self.records_by_pmcid.get(normalized_pmcid)
        return None

    def close(self) -> None:
        if self._sqlite_connection:
            self._sqlite_connection.close()
            self._sqlite_connection = None

    def _load_json(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            rows = []
            for key, value in data.items():
                if isinstance(value, dict):
                    row = dict(value)
                    row.setdefault("nct_id", key)
                else:
                    row = {"nct_id": key, "eligibility_criteria": value}
                rows.append(row)
        elif isinstance(data, list):
            rows = data
        else:
            return
        for row in rows:
            if isinstance(row, dict):
                self._add_row(row)

    def _load_csv(self, path: Path) -> None:
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self._add_row(row)

    def _find_sqlite_record(self, nct_id: str) -> Optional[RegistryRecord]:
        if not self.sqlite_path or not nct_id:
            return None

        connection = self._sqlite()
        row = connection.execute(
            """
            SELECT nct_id, conditions, study_type, sex, minimum_age, maximum_age,
                   eligibility_criteria
            FROM registry_criteria
            WHERE nct_id = ?
            LIMIT 1
            """,
            (nct_id,),
        ).fetchone()
        if not row:
            return None
        return self._record_from_sqlite_row(row)

    def _find_sqlite_reference_record(
        self,
        pmids: Iterable[str],
        dois: Iterable[str],
        article_title: str,
    ) -> Optional[RegistryRecord]:
        normalized_pmids = sorted({self._normalize_pmid(pmid) for pmid in pmids if self._normalize_pmid(pmid)})
        normalized_dois = sorted({self._normalize_doi(doi) for doi in dois if self._normalize_doi(doi)})
        if not self.sqlite_path or (not normalized_pmids and not normalized_dois):
            return None

        connection = self._sqlite()
        if not self._sqlite_table_exists("registry_references"):
            return None

        rows: List[Tuple[str, sqlite3.Row]] = []
        if self.enable_pmid_reference_lookup and normalized_pmids:
            rows.extend(self._fetch_reference_rows("pmid", normalized_pmids))
        if self.enable_doi_reference_lookup and normalized_dois and self._sqlite_column_exists("registry_references", "doi"):
            rows.extend(self._fetch_reference_rows("doi", normalized_dois))
        if not rows:
            return None

        best_by_nct: Dict[str, Tuple[float, str, sqlite3.Row]] = {}
        for source, row in rows:
            score = self._reference_match_score(row, article_title, source)
            if not self._reference_type_allowed(row, article_title, score, source):
                continue
            existing = best_by_nct.get(row["nct_id"])
            if existing is None or score > existing[0]:
                best_by_nct[row["nct_id"]] = (score, source, row)

        ranked = sorted(best_by_nct.values(), key=lambda item: item[0], reverse=True)
        if not ranked or ranked[0][0] < self.pmid_reference_min_score:
            return None

        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < self.pmid_reference_min_gap:
            return None

        score, source, row = ranked[0]
        record = self._record_from_sqlite_row(row)
        record.match_method = f"aact_{source}_{self._clean(row['reference_type']).lower()}"
        record.match_score = min(score, 1.0)
        return record

    def _fetch_reference_rows(self, column: str, values: List[str]) -> List[Tuple[str, sqlite3.Row]]:
        if column not in {"pmid", "doi"} or not values:
            return []
        connection = self._sqlite()
        placeholders = ",".join("?" for _ in values)
        doi_select = "refs.doi" if self._sqlite_column_exists("registry_references", "doi") else "'' AS doi"
        rows = connection.execute(
            f"""
            SELECT refs.pmid, {doi_select}, refs.nct_id, refs.reference_type, refs.citation,
                   criteria.conditions, criteria.study_type, criteria.sex,
                   criteria.minimum_age, criteria.maximum_age,
                   criteria.eligibility_criteria, criteria.registry_title
            FROM registry_references AS refs
            JOIN registry_criteria AS criteria ON criteria.nct_id = refs.nct_id
            WHERE refs.{column} IN ({placeholders})
            """,
            tuple(values),
        ).fetchall()
        return [(column, row) for row in rows]

    def _find_sqlite_title_record(self, article_title: str) -> Optional[RegistryRecord]:
        if not self.enable_title_lookup or not self.sqlite_path or not article_title:
            return None
        if not self._sqlite_table_exists("registry_titles_fts"):
            return None

        terms = self._title_token_list(article_title)
        if len(terms) < 4:
            return None
        query = self._fts_or_query(terms[:12])
        if not query:
            return None

        connection = self._sqlite()
        rows = connection.execute(
            """
            SELECT criteria.nct_id, criteria.conditions, criteria.study_type, criteria.sex,
                   criteria.minimum_age, criteria.maximum_age,
                   criteria.eligibility_criteria, criteria.registry_title
            FROM registry_titles_fts AS titles
            JOIN registry_criteria AS criteria ON criteria.nct_id = titles.nct_id
            WHERE registry_titles_fts MATCH ?
            ORDER BY bm25(registry_titles_fts)
            LIMIT ?
            """,
            (query, self.title_lookup_max_candidates),
        ).fetchall()
        if not rows:
            return None

        scored = []
        for row in rows:
            similarity = self._title_match_score(article_title, row["registry_title"])
            if similarity <= 0:
                continue
            scored.append((similarity, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored or scored[0][0] < self.title_lookup_min_similarity:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < self.title_lookup_min_gap:
            return None

        score, row = scored[0]
        record = self._record_from_sqlite_row(row)
        record.match_method = "aact_title"
        record.match_score = score
        return record

    def _find_sqlite_metadata_record(self, article_title: str, article_text: str) -> Optional[RegistryRecord]:
        if not self.enable_metadata_lookup or not self.sqlite_path or not article_title:
            return None
        if not self._sqlite_table_exists("registry_metadata_fts"):
            return None

        terms = self._title_token_list(article_title)
        if len(terms) < 4:
            return None
        query = self._fts_or_query(terms[:14])
        if not query:
            return None

        connection = self._sqlite()
        rows = connection.execute(
            """
            SELECT criteria.nct_id, criteria.conditions, criteria.study_type, criteria.sex,
                   criteria.minimum_age, criteria.maximum_age,
                   criteria.eligibility_criteria, criteria.registry_title,
                   metadata.acronym, metadata.condition_text, metadata.intervention_text
            FROM registry_metadata_fts AS metadata_fts
            JOIN registry_metadata AS metadata ON metadata.nct_id = metadata_fts.nct_id
            JOIN registry_criteria AS criteria ON criteria.nct_id = metadata_fts.nct_id
            WHERE registry_metadata_fts MATCH ?
            ORDER BY bm25(registry_metadata_fts)
            LIMIT ?
            """,
            (query, self.metadata_lookup_max_candidates),
        ).fetchall()
        if not rows:
            return None

        scored = []
        search_text = f"{article_title} {article_text}"
        for row in rows:
            score = self._metadata_match_score(article_title, search_text, row)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored or scored[0][0] < self.metadata_lookup_min_score:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < self.metadata_lookup_min_gap:
            return None

        score, row = scored[0]
        record = self._record_from_sqlite_row(row)
        record.match_method = "aact_metadata"
        record.match_score = score
        return record

    def _metadata_match_score(self, article_title: str, article_text: str, row: sqlite3.Row) -> float:
        title_score = self._title_match_score(article_title, row["registry_title"])
        condition_score = self._metadata_overlap(article_text, row["condition_text"])
        intervention_score = self._metadata_overlap(article_text, row["intervention_text"])
        acronym_score = self._acronym_match_score(article_text, row["acronym"])

        if title_score < 0.45 and acronym_score == 0:
            return 0.0
        if title_score < 0.55 and condition_score < 0.25 and intervention_score < 0.25:
            return 0.0

        return (
            0.62 * title_score
            + 0.16 * condition_score
            + 0.16 * intervention_score
            + 0.06 * acronym_score
        )

    def _metadata_overlap(self, article_text: object, metadata_text: object) -> float:
        article_tokens = self._content_tokens(article_text)
        metadata_tokens = self._content_tokens(metadata_text)
        if not article_tokens or not metadata_tokens:
            return 0.0
        shared = article_tokens & metadata_tokens
        if not shared:
            return 0.0
        precision = len(shared) / len(metadata_tokens)
        recall = len(shared) / len(article_tokens)
        return min(1.0, 0.75 * precision + 0.25 * recall)

    def _acronym_match_score(self, article_text: object, acronym: object) -> float:
        value = self._clean(acronym)
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{2,14}", value):
            return 0.0
        pattern = rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])"
        return 1.0 if re.search(pattern, str(article_text or ""), flags=re.IGNORECASE) else 0.0

    def _title_match_score(self, article_title: object, registry_title: object) -> float:
        article_tokens = set(self._title_token_list(article_title))
        registry_tokens = set(self._title_token_list(registry_title))
        if len(article_tokens) < 4 or len(registry_tokens) < 4:
            return 0.0
        shared = article_tokens & registry_tokens
        if len(shared) < 4:
            return 0.0
        precision = len(shared) / len(registry_tokens)
        recall = len(shared) / len(article_tokens)
        if precision < 0.55 or recall < 0.45:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        jaccard = len(shared) / len(article_tokens | registry_tokens)
        return 0.75 * f1 + 0.25 * jaccard

    def _fts_or_query(self, terms: List[str]) -> str:
        clean_terms = []
        for term in terms:
            cleaned = re.sub(r"[^a-z0-9]", "", term.lower())
            if cleaned and len(cleaned) > 2:
                clean_terms.append(cleaned)
        return " OR ".join(dict.fromkeys(clean_terms))

    def _sqlite_table_exists(self, table_name: str) -> bool:
        connection = self._sqlite()
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
            (table_name,),
        ).fetchone()
        return row is not None

    def _sqlite_column_exists(self, table_name: str, column_name: str) -> bool:
        connection = self._sqlite()
        rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        return any(row["name"] == column_name for row in rows)

    def _sqlite(self) -> sqlite3.Connection:
        if self._sqlite_connection is None:
            self._sqlite_connection = sqlite3.connect(str(self.sqlite_path))
            self._sqlite_connection.row_factory = sqlite3.Row
        return self._sqlite_connection

    def _record_from_sqlite_row(self, row: sqlite3.Row) -> RegistryRecord:
        return RegistryRecord(
            nct_id=row["nct_id"],
            eligibility_criteria=self._clean_criteria(row["eligibility_criteria"]),
            conditions=self._parse_list(row["conditions"]),
            study_type=self._normalize_enum(row["study_type"]),
            sex=self._normalize_enum(row["sex"]),
            minimum_age=self._normalize_age(row["minimum_age"]),
            maximum_age=self._normalize_age(row["maximum_age"]),
            match_method="aact_sqlite",
            match_score=1.0,
        )

    def _reference_match_score(self, row: sqlite3.Row, article_title: str, source: str) -> float:
        reference_type = self._clean(row["reference_type"]).upper()
        base = {"DERIVED": 0.94, "RESULT": 0.91, "BACKGROUND": 0.86}.get(reference_type, 0.0)
        if source == "doi":
            base += 0.02
        citation_similarity = self._token_similarity(article_title, row["citation"])
        registry_title_similarity = self._token_similarity(article_title, row["registry_title"])
        return base + 0.07 * citation_similarity + 0.04 * registry_title_similarity

    def _reference_type_allowed(
        self,
        row: sqlite3.Row,
        article_title: str,
        score: float,
        source: str,
    ) -> bool:
        reference_type = self._clean(row["reference_type"]).upper()
        if reference_type in {"RESULT", "DERIVED"}:
            return True
        if reference_type != "BACKGROUND" or not self.allow_background_reference_lookup:
            return False
        if source == "doi":
            min_score = self.doi_background_reference_min_score
            min_title_similarity = self.doi_background_reference_min_title_similarity
        else:
            min_score = self.pmid_background_reference_min_score
            min_title_similarity = self.pmid_background_reference_min_title_similarity
        return (
            score >= min_score
            and self._token_similarity(article_title, row["citation"]) >= min_title_similarity
        )

    def _token_similarity(self, left: object, right: object) -> float:
        left_tokens = self._content_tokens(left)
        right_tokens = self._content_tokens(right)
        if not left_tokens or not right_tokens:
            return 0.0
        intersection = left_tokens & right_tokens
        precision = len(intersection) / len(right_tokens)
        recall = len(intersection) / len(left_tokens)
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def _content_tokens(self, value: object) -> Set[str]:
        return set(self._content_token_list(value))

    def _content_token_list(self, value: object) -> List[str]:
        stopwords = {
            "a", "an", "and", "are", "as", "at", "by", "for", "from", "in",
            "into", "is", "of", "on", "or", "the", "to", "with", "without",
            "study", "trial", "patients", "patient",
        }
        tokens = []
        for token in re.findall(r"[a-z0-9]+", str(value or "").lower()):
            if len(token) > 2 and token not in stopwords:
                tokens.append(token)
        return [
            token
            for token in tokens
            if tokens.count(token) == 1 or not token.isdigit()
        ]

    def _title_token_list(self, value: object) -> List[str]:
        title_stopwords = {
            "clinical", "randomized", "randomised", "prospective", "retrospective",
            "multicenter", "multicentre", "observational", "study", "trial",
            "patients", "patient", "using", "based", "versus", "effect", "effects",
        }
        return [
            token
            for token in self._content_token_list(value)
            if token not in title_stopwords
        ]

    def _add_row(self, row: Dict[str, object]) -> None:
        trial_id = self._first_value(row, self.ID_COLUMNS)
        pmcid = self._normalize_pmcid(self._first_value(row, self.PMCID_COLUMNS))
        if not trial_id and not pmcid:
            return
        normalized_id = self._normalize_trial_id(trial_id) if trial_id else ""
        criteria = self._first_value(row, self.CRITERIA_COLUMNS)
        if not criteria:
            inclusion = self._first_value(row, self.INCLUSION_COLUMNS)
            exclusion = self._first_value(row, self.EXCLUSION_COLUMNS)
            criteria = self._combine_inclusion_exclusion(inclusion, exclusion)
        criteria = self._clean_criteria(criteria)
        record = RegistryRecord(
            nct_id=normalized_id,
            pmcid=pmcid,
            eligibility_criteria=criteria,
            conditions=self._parse_list(self._first_value(row, self.CONDITION_COLUMNS)),
            study_type=self._normalize_enum(self._first_value(row, self.STUDY_TYPE_COLUMNS)),
            sex=self._normalize_enum(self._first_value(row, self.SEX_COLUMNS)),
            minimum_age=self._normalize_age(self._first_value(row, self.MIN_AGE_COLUMNS)),
            maximum_age=self._normalize_age(self._first_value(row, self.MAX_AGE_COLUMNS)),
            match_method=self._clean(self._first_value(row, self.MATCH_METHOD_COLUMNS)),
            match_score=self._parse_float(self._first_value(row, self.MATCH_SCORE_COLUMNS)),
        )
        if self._has_record_value(record):
            if normalized_id and self._should_replace(self.records_by_trial_id.get(normalized_id), record):
                self.records_by_trial_id[normalized_id] = record
            if pmcid and self._should_replace(self.records_by_pmcid.get(pmcid), record):
                self.records_by_pmcid[pmcid] = record
        if normalized_id and criteria:
            self.criteria_by_trial_id[normalized_id] = criteria

    def _first_value(self, row: Dict[str, object], columns: Iterable[str]) -> str:
        for column in columns:
            value = row.get(column)
            if value is not None and str(value).strip():
                return str(value)
        lower_row = {str(key).lower(): value for key, value in row.items()}
        for column in columns:
            value = lower_row.get(column.lower())
            if value is not None and str(value).strip():
                return str(value)
        return ""

    def _combine_inclusion_exclusion(self, inclusion: str, exclusion: str) -> str:
        parts = []
        if inclusion:
            parts.append(f"Inclusion Criteria: {inclusion}")
        if exclusion:
            parts.append(f"Exclusion Criteria: {exclusion}")
        return " ".join(parts)

    def _normalize_trial_id(self, value: object) -> str:
        match = re.search(r"\bNCT\s*[-:]?\s*(\d{8})\b", str(value), flags=re.IGNORECASE)
        return f"NCT{match.group(1)}" if match else str(value).strip().upper()

    def _normalize_pmcid(self, value: object) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        match = re.search(r"\bPMC\s*[-:]?\s*(\d+)\b", text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
        digit_match = re.search(r"\b(\d{4,})\b", text)
        return digit_match.group(1) if digit_match else text.upper()

    def _normalize_pmid(self, value: object) -> str:
        match = re.search(r"\b(\d{4,})\b", str(value or ""))
        return match.group(1) if match else ""

    def _normalize_doi(self, value: object) -> str:
        text = str(value or "").strip().lower()
        match = re.search(r"\b10\.\d{4,9}/[^\s,;\"'<>]+", text, flags=re.IGNORECASE)
        if not match:
            return ""
        return match.group(0).rstrip(".).]").lower()

    def _clean(self, value: object) -> str:
        text = str(value or "").replace("\xa0", " ")
        return re.sub(r"\s+", " ", text).strip()

    def _clean_criteria(self, value: object) -> str:
        text = str(value or "").replace("\xa0", " ").replace("\r", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _parse_list(self, value: str) -> List[str]:
        value = self._clean(value)
        if not value:
            return []
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, str):
            items = [parsed]
        else:
            items = re.split(r"\s*[;|]\s*", value)
        return [self._clean(item) for item in items if self._clean(item)]

    def _normalize_enum(self, value: str) -> str:
        value = self._clean(value).upper()
        if value in {"N/A", "NA", "NONE", "NULL", "NOT_SPECIFIED", "NOT SPECIFIED"}:
            return ""
        return value

    def _normalize_age(self, value: str) -> str:
        value = self._clean(value)
        if not value or value.upper() in {"N/A", "NA", "NONE", "NULL"}:
            return ""
        return value

    def _parse_float(self, value: str) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _should_replace(
        self,
        existing: Optional[RegistryRecord],
        candidate: RegistryRecord,
    ) -> bool:
        if existing is None:
            return True
        return self._record_priority(candidate) >= self._record_priority(existing)

    def _record_priority(self, record: RegistryRecord) -> float:
        method = record.match_method.lower()
        if "inferred" in method or "search" in method:
            base = 50.0
        elif record.nct_id:
            base = 100.0
        else:
            base = 25.0
        return base + min(max(record.match_score, 0.0), 1.0)

    def _has_record_value(self, record: RegistryRecord) -> bool:
        return any(
            [
                record.eligibility_criteria,
                record.conditions,
                record.study_type,
                record.sex,
                record.minimum_age,
                record.maximum_age,
            ]
        )
