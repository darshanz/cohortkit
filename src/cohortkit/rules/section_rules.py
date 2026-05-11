from typing import Iterable

from cohortkit.parsers.nxml_parser import Section
from cohortkit.parsers.text_processor import clean_text, contains_any


class SectionSelector:
    def select_by_title(self, sections: Iterable[Section], terms: Iterable[str]) -> str:
        return clean_text(
            " ".join(section.text for section in sections if contains_any(section.title, terms))
        )
