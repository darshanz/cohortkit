import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Union

from lxml import etree

from cohortkit.parsers.text_processor import clean_text, contains_any


@dataclass
class Section:
    title: str
    text: str
    section_type: str = ""


@dataclass
class ParsedArticle:
    pmcid: str
    pmids: List[str] = field(default_factory=list)
    dois: List[str] = field(default_factory=list)
    title: str = ""
    abstract: str = ""
    keywords: List[str] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)
    trial_ids: List[str] = field(default_factory=list)
    full_text: str = ""
    methods_text: str = ""
    eligibility_text: str = ""
    eligibility_candidates: List["TextCandidate"] = field(default_factory=list)


@dataclass
class TextCandidate:
    order: int
    title: str
    text: str
    score: float


class NXMLParser:
    METHOD_TITLE_TERMS = (
        "method",
        "materials",
        "patient",
        "participant",
        "population",
        "study design",
        "data source",
    )
    ELIGIBILITY_TITLE_TERMS = (
        "eligibility",
        "inclusion",
        "exclusion",
        "criteria",
        "participants",
        "patients",
        "study population",
        "subjects",
    )
    ELIGIBILITY_TEXT_TERMS = (
        "inclusion criteria",
        "exclusion criteria",
        "eligible",
        "eligibility",
        "inclusion",
        "exclusion",
        "included if",
        "excluded if",
        "were included",
        "were excluded",
        "included patients",
        "excluded patients",
        "participants were",
        "patients were",
        "written informed consent",
        "informed consent",
    )
    NEGATIVE_TITLE_TERMS = (
        "result",
        "discussion",
        "conclusion",
        "references",
        "funding",
        "acknowledg",
        "conflict",
        "supplement",
        "figure",
    )
    NEGATIVE_TEXT_TERMS = (
        "mouse",
        "mice",
        "rat ",
        "rats",
        "animal model",
        "cell line",
        "in vitro",
        "western blot",
    )

    def parse(self, nxml_path: Union[str, Path]) -> ParsedArticle:
        path = Path(nxml_path)
        pmcid = self._pmcid_from_path(path)
        if not path.exists():
            return ParsedArticle(pmcid=pmcid)

        root = self._parse_root(path)

        pmids = self._extract_article_ids(root, "pmid")
        dois = self._extract_article_ids(root, "doi")
        title = self._first_text(root, ".//*[local-name()='article-title']")
        abstract = self._joined_texts(root, ".//*[local-name()='abstract']")
        keywords = [
            clean_text(text)
            for text in root.xpath(".//*[local-name()='kwd']/text()")
            if clean_text(text)
        ]
        sections = self._extract_sections(root)
        body_text = " ".join(section.text for section in sections if section.text)
        full_text = clean_text(" ".join([title, abstract, " ".join(keywords), body_text]))
        trial_ids = self._extract_trial_ids(root, full_text)
        methods_text = self._select_section_text(sections, self.METHOD_TITLE_TERMS)
        eligibility_candidates = self._rank_eligibility_candidates(root)
        eligibility_text = self._extract_eligibility_text(
            root,
            sections,
            methods_text,
            abstract,
            eligibility_candidates,
        )

        return ParsedArticle(
            pmcid=pmcid,
            pmids=pmids,
            dois=dois,
            title=title,
            abstract=abstract,
            keywords=keywords,
            sections=sections,
            trial_ids=trial_ids,
            full_text=full_text,
            methods_text=methods_text,
            eligibility_text=eligibility_text,
            eligibility_candidates=eligibility_candidates,
        )

    def rank_eligibility_candidates(
        self,
        nxml_path: Union[str, Path],
        limit: Optional[int] = None,
    ) -> List[TextCandidate]:
        """Return scored paragraph/list candidates for eligibility text diagnostics."""
        path = Path(nxml_path)
        if not path.exists():
            return []
        candidates = self._rank_eligibility_candidates(self._parse_root(path))
        return candidates[:limit] if limit else candidates

    def _extract_sections(self, root: etree._Element) -> List[Section]:
        sections: List[Section] = []
        for sec in root.xpath(".//*[local-name()='body']//*[local-name()='sec']"):
            title = self._direct_child_text(sec, "title")
            text_parts = []
            for child in sec:
                if not isinstance(child.tag, str):
                    continue
                if self._local_name(child) == "title":
                    continue
                child_text = clean_text(" ".join(child.itertext()))
                if child_text:
                    text_parts.append(child_text)
            text = clean_text(" ".join(text_parts))
            if title or text:
                sections.append(
                    Section(
                        title=title,
                        text=text,
                        section_type=(sec.get("sec-type") or ""),
                    )
                )
        return sections

    def _extract_eligibility_text(
        self,
        root: etree._Element,
        sections: List[Section],
        methods_text: str,
        abstract: str,
        candidates: Optional[List[TextCandidate]] = None,
    ) -> str:
        candidates = candidates if candidates is not None else self._rank_eligibility_candidates(root)
        strong = [candidate for candidate in candidates if candidate.score >= 6.0]
        if strong:
            return self._join_candidates(strong, max_chars=5000)

        moderate = [candidate for candidate in candidates if candidate.score >= 3.5]
        if moderate:
            return self._join_candidates(moderate[:8], max_chars=3500)

        titled_matches = [
            section.text
            for section in sections
            if contains_any(section.title, self.ELIGIBILITY_TITLE_TERMS) and section.text
        ]
        if titled_matches:
            return clean_text(" ".join(titled_matches))[:3500]

        fallback = self._best_methods_fallback(root, methods_text, abstract)
        return fallback if fallback else "Not Specified"

    def _rank_eligibility_candidates(self, root: etree._Element) -> List[TextCandidate]:
        candidates = []
        order = 0
        nodes = root.xpath(
            ".//*[local-name()='body']//*[local-name()='p' or local-name()='list-item']"
        )
        for node in nodes:
            text = clean_text(" ".join(node.itertext()))
            if len(text) < 25:
                continue
            title = self._ancestor_title(node)
            score = self._eligibility_score(title, text)
            if score <= 0:
                continue
            candidates.append(TextCandidate(order=order, title=title, text=text, score=score))
            order += 1

        return sorted(candidates, key=lambda c: (-c.score, c.order))

    def _eligibility_score(self, title: str, text: str) -> float:
        title_low = title.lower()
        text_low = text.lower()
        score = 0.0

        if contains_any(title_low, self.NEGATIVE_TITLE_TERMS):
            score -= 3.0
        if contains_any(text_low, self.NEGATIVE_TEXT_TERMS):
            score -= 2.0

        if contains_any(title_low, self.ELIGIBILITY_TITLE_TERMS):
            score += 4.0
        if contains_any(title_low, self.METHOD_TITLE_TERMS):
            score += 1.5

        phrase_weights = {
            "inclusion criteria": 6.0,
            "exclusion criteria": 6.0,
            "eligibility criteria": 6.0,
            "eligible for inclusion": 4.0,
            "eligible patients": 3.0,
            "eligible participants": 3.0,
            "were eligible": 3.0,
            "was eligible": 3.0,
            "included if": 3.0,
            "excluded if": 3.0,
            "were included": 2.0,
            "were excluded": 2.0,
            "informed consent": 1.5,
            "participants": 1.0,
            "patients": 1.0,
            "subjects": 1.0,
            "recruited": 1.0,
            "enrolled": 1.0,
        }
        for phrase, weight in phrase_weights.items():
            if phrase in text_low:
                score += weight

        if re.search(r"\b(age|aged|years old|years of age|adult|pediatric|paediatric)\b", text_low):
            score += 1.5
        if re.search(r"\b(male|female|men|women|sex|gender)\b", text_low):
            score += 0.75
        if re.search(r"\b(criteria|criterion)\b", text_low):
            score += 1.0
        if re.search(r"\b(n\s*=\s*\d+|mean|median|interquartile|confidence interval)\b", text_low):
            score -= 1.5
        if len(text) > 1200 and "criteria" not in text_low:
            score -= 1.0

        return score

    def _join_candidates(self, candidates: List[TextCandidate], max_chars: int) -> str:
        selected = sorted(candidates, key=lambda c: c.order)
        parts = []
        seen = set()
        for candidate in selected:
            text = candidate.text
            key = text[:160].lower()
            if key in seen:
                continue
            seen.add(key)
            parts.append(text)
            joined = clean_text(" ".join(parts))
            if len(joined) >= max_chars:
                return joined[:max_chars]
        return clean_text(" ".join(parts))[:max_chars]

    def _parse_root(self, path: Path) -> etree._Element:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        return etree.parse(str(path), parser).getroot()

    def _extract_article_ids(self, root: etree._Element, id_type: str) -> List[str]:
        values = []
        for node in root.xpath(".//*[local-name()='article-id']"):
            if (node.get("pub-id-type") or "").lower() != id_type.lower():
                continue
            value = clean_text(" ".join(node.itertext()))
            if value:
                values.append(value)
        return sorted(set(values))

    def _extract_trial_ids(self, root: etree._Element, full_text: str) -> List[str]:
        raw_text = " ".join(root.itertext())
        combined = f"{full_text} {raw_text}"
        matches = re.findall(r"\bNCT\s*[-:]?\s*(\d{8})\b", combined, flags=re.IGNORECASE)
        return sorted({f"NCT{match}" for match in matches})

    def _best_methods_fallback(self, root: etree._Element, methods_text: str, abstract: str) -> str:
        candidates = []
        for node in root.xpath(".//*[local-name()='body']//*[local-name()='p']"):
            text = clean_text(" ".join(node.itertext()))
            title = self._ancestor_title(node)
            low = text.lower()
            if (
                contains_any(title, self.METHOD_TITLE_TERMS)
                and re.search(r"\b(patient|participant|subject|cohort|enrolled|recruited)\b", low)
                and not contains_any(title, self.NEGATIVE_TITLE_TERMS)
            ):
                candidates.append(text)
        if candidates:
            return clean_text(" ".join(candidates[:4]))[:2500]
        if methods_text:
            return clean_text(methods_text)[:1800]
        return clean_text(abstract)[:1200] if abstract else ""

    def _select_section_text(self, sections: List[Section], title_terms: Iterable[str]) -> str:
        matches = [
            section.text
            for section in sections
            if contains_any(section.title, title_terms) and section.text
        ]
        return clean_text(" ".join(matches))

    def _first_text(self, root: etree._Element, xpath: str) -> str:
        matches = root.xpath(xpath)
        if not matches:
            return ""
        return clean_text(" ".join(matches[0].itertext()))

    def _joined_texts(self, root: etree._Element, xpath: str) -> str:
        return clean_text(" ".join(" ".join(node.itertext()) for node in root.xpath(xpath)))

    def _direct_child_text(self, node: etree._Element, child_name: str) -> str:
        for child in node:
            if self._local_name(child) == child_name:
                return clean_text(" ".join(child.itertext()))
        return ""

    def _ancestor_title(self, node: etree._Element) -> str:
        titles = []
        for ancestor in node.iterancestors():
            if self._local_name(ancestor) != "sec":
                continue
            title = self._direct_child_text(ancestor, "title")
            if title:
                titles.append(title)
        return " / ".join(reversed(titles))

    def _local_name(self, node: etree._Element) -> str:
        if not isinstance(node.tag, str):
            return ""
        return etree.QName(node).localname

    def _pmcid_from_path(self, path: Path) -> str:
        stem = path.stem
        return stem[3:] if stem.upper().startswith("PMC") else stem
