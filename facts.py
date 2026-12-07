"""Structured catalog facts: course credits, prerequisites and program totals are read
off the catalog text itself. They answer those question types exactly and tell a listed
course from an invented one, which a similarity score cannot.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, NamedTuple, Optional

import pandas as pd

from chunking import load_master_pages
from config import PATHS

COURSE_CODE = re.compile(r"\b([A-Za-z]{2,6})\s*[- ]?\s*(\d{3})\b")
COURSE_HEADING = re.compile(r"^([A-Z]{2,6})\s*(\d{3}):$")
CREDIT_LINE = re.compile(r"^(\d+(?:-\d+)?)\s+credits?\.?$", re.IGNORECASE)
CREDIT_INTENT = re.compile(r"\bcredits?\b", re.IGNORECASE)
PREREQ_INTENT = re.compile(
    r"prereq|before (taking|i take|enrolling|i enroll|i can take|registering)|"
    r"\bneed(ed)?\b.*\b(take|taking|enroll|register)|to be able to take|"
    r"requirements? (to|for) (tak|enroll|regist)|eligib|qualif",
    re.IGNORECASE,
)
ENTRY_FIELD_LABELS = (
    "Recommended Prerequisites?:",
    "Prerequisites?:",
    "Registration Restrictions:",
    "Schedule Type:",
    "Grading:",
)
ENTRY_FIELD_END = r"(?=\s*(?:" + "|".join(ENTRY_FIELD_LABELS) + r"|$))"
COURSE_PAGE_TITLE = "Official GMU course catalog"
LEAD_IN_WORDS = {
    "for",
    "the",
    "of",
    "in",
    "is",
    "does",
    "do",
    "credits",
    "credit",
    "require",
    "required",
    "requires",
    "a",
    "an",
    "at",
    "gmu",
    "mason",
    "program",
    "degree",
    "to",
    "about",
    "take",
    "complete",
    "finish",
}


class Fact(NamedTuple):
    """An exact answer with the catalog page it comes from."""

    answer: str
    url: str
    title: str


@dataclass(frozen=True)
class CatalogFacts:
    # "AIT 626" -> title, credits, required, recommended, restriction, url
    courses: dict[str, dict[str, str]]
    programs: tuple[
        tuple[str, dict[str, Any]], ...
    ]  # (normalized title alias, program fact)


def course_code(match: re.Match[str]) -> str:
    return f"{match.group(1).upper()} {match.group(2)}"


def nonblank_lines(text: str) -> list[str]:
    return [line.strip() for line in str(text).splitlines() if line.strip()]


def entry_field(label: str, text: str) -> str:
    match = re.search(label + r"\s*(.*?)" + ENTRY_FIELD_END, text)
    return match.group(1).strip() if match else ""


def first_occurrences(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """A dict keeping the first value seen for each key, in first-seen order."""
    kept: dict[str, Any] = {}
    for key, value in pairs:
        kept.setdefault(key, value)
    return kept


def course_entry(
    lines: list[str], start: int, end: int, url: str
) -> tuple[str, dict[str, str]]:
    """The entry whose heading is lines[start] and whose body runs to lines[end]."""
    code = course_code(COURSE_HEADING.match(lines[start]))
    credit = next(
        filter(None, map(CREDIT_LINE.match, lines[start + 1 : start + 6])), None
    )
    text = " ".join(lines[start + 1 : end])
    return code, {
        "title": lines[start + 1].rstrip(".") if start + 1 < end else code,
        "credits": credit.group(1) if credit else "",
        "required": entry_field(r"(?<!Recommended )Prerequisites?:", text),
        "recommended": entry_field(r"Recommended Prerequisites?:", text),
        "restriction": entry_field(r"Registration Restrictions:", text),
        "url": url,
    }


def page_course_entries(page: Any) -> list[tuple[str, dict[str, str]]]:
    lines = nonblank_lines(page.body_text)
    starts = [index for index, line in enumerate(lines) if COURSE_HEADING.match(line)]
    ends = starts[1:] + [len(lines)]
    return [
        course_entry(lines, start, end, str(page.url))
        for start, end in zip(starts, ends)
    ]


def course_entries(master: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Every 'SUBJ 123:' heading on the course pages -> title, credits and prerequisite
    fields; the first listing of a code wins.
    """
    course_pages = master[master["page_type"] == "course"].itertuples(index=False)
    return first_occurrences(
        entry for page in course_pages for entry in page_course_entries(page)
    )


TOTAL_CREDITS = re.compile(
    r"Degree Requirements\s+Total credits:\s*(\d{1,3})\b", re.IGNORECASE
)


def program_total(page: Any) -> Optional[dict[str, Any]]:
    """The 'Total credits: N' line under Degree Requirements, from the page head."""
    head = re.sub(r"\s+", " ", str(page.body_text))[:6000]
    match = TOTAL_CREDITS.search(head)
    if not match:
        return None
    return {"title": page.title, "credits": match.group(1), "url": str(page.url)}


def program_totals(master: pd.DataFrame) -> list[dict[str, Any]]:
    """One total per program title, from the first page that states it."""
    program_pages = master[master["page_type"] == "program"].itertuples(index=False)
    totals = (total for total in map(program_total, program_pages) if total)
    return list(first_occurrences((total["title"], total) for total in totals).values())


def normalize_phrase(text: str) -> str:
    return " " + " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()) + " "


def program_title_aliases(title: str) -> list[str]:
    """Title forms a student may type: full, without the 'XX:' prefix, 'MS in X'."""
    base = title.split(":", 1)[1].strip() if ":" in title else title
    degree_forms: list[str] = []
    if "," in base:
        name, degree = [part.strip() for part in base.rsplit(",", 1)]
        degree_forms = [f"{name} {degree}", f"{degree} in {name}"]
    forms = [title, base, *degree_forms]
    return list(dict.fromkeys(normalize_phrase(form) for form in forms))


@functools.lru_cache(maxsize=1)
def catalog_facts() -> CatalogFacts:
    """Parsed once per process from the master page table; empty before `prepare` has
    run.
    """
    if not PATHS.master_pages.exists():
        return CatalogFacts({}, ())
    master = load_master_pages()
    program_aliases = tuple(
        (alias, fact)
        for fact in program_totals(master)
        for alias in program_title_aliases(fact["title"])
    )
    return CatalogFacts(course_entries(master), program_aliases)


# Catalog subjects that are also English words: "MATH 113 or 114" is not OR 114.
WORD_SUBJECTS = frozenset({"or", "it", "me", "law"})


def is_course_subject(letters: str) -> bool:
    """A subject code, unless it is one of WORD_SUBJECTS written in lowercase."""
    return letters.isupper() or letters.lower() not in WORD_SUBJECTS


def unknown_course_codes(query: str) -> list[str]:
    """Course codes in the query whose subject the catalog lists but whose number it
    does not.
    """
    known = catalog_facts().courses
    subjects = {code.split()[0] for code in known}
    codes = (
        f"{letters.upper()} {digits}"
        for letters, digits in re.findall(
            r"\b([A-Za-z]{2,6})\s*[- ]?\s*(\d{3,4})\b", query
        )
        if is_course_subject(letters)
    )
    return [code for code in codes if code.split()[0] in subjects and code not in known]


def credit_sentence(code: str, entry: dict[str, str]) -> str:
    return f"{code} ({entry['title']}) is {entry['credits']} credits."


def course_credit_fact(query: str) -> Optional[Fact]:
    """'How many credits is AIT 626?' -> 'AIT 626 (Title) is 3 credits.'"""
    match = COURSE_CODE.search(query) if CREDIT_INTENT.search(query) else None
    entry = catalog_facts().courses.get(course_code(match)) if match else None
    if entry is None or not entry["credits"]:
        return None
    code = course_code(match)
    return Fact(credit_sentence(code, entry), entry["url"], COURSE_PAGE_TITLE)


def course_prerequisite_fact(query: str) -> Optional[Fact]:
    """'What do I need before taking AIT 626?' -> the entry's prerequisite and
    restriction lines.
    """
    if not PREREQ_INTENT.search(query) or CREDIT_INTENT.search(query):
        return None
    match = COURSE_CODE.search(query)
    entry = catalog_facts().courses.get(course_code(match)) if match else None
    if entry is None:
        return None
    code = course_code(match)
    if entry["required"]:
        required = f"prerequisite: {entry['required']}"
    else:
        required = "no required prerequisite is listed."
    recommended = ""
    if entry["recommended"]:
        recommended = f"Recommended prerequisite: {entry['recommended']}"
    restriction = ""
    if entry["restriction"]:
        restriction = f"Registration restrictions: {entry['restriction'].rstrip('.')}."
    parts = [f"{code} ({entry['title']}):", required, recommended, restriction]
    return Fact(
        " ".join(part for part in parts if part), entry["url"], COURSE_PAGE_TITLE
    )


def alias_length(match: tuple[str, dict[str, Any]]) -> int:
    return len(match[0])


def program_credit_fact(query: str) -> Optional[Fact]:
    """A credits question naming a catalog program title -> its parsed total; longest
    title wins.
    """
    if not CREDIT_INTENT.search(query):
        return None
    query_norm = normalize_phrase(query)

    def preceded_by_lead_in(alias: str) -> bool:
        # "Forensic Accounting, MS" must not match "Accounting, MS":
        # the word before the title must be a lead-in word.
        position = query_norm.find(alias)
        preceding = query_norm[:position].split()
        return position >= 0 and (not preceding or preceding[-1] in LEAD_IN_WORDS)

    programs = catalog_facts().programs
    matches = [
        (alias, total) for alias, total in programs if preceded_by_lead_in(alias)
    ]
    if not matches:
        return None
    longest_alias, total = max(matches, key=alias_length)
    answer = f"{total['title']} requires {total['credits']} total credits."
    return Fact(answer, total["url"], total["title"])


CATALOG_LOOKUPS: tuple[Callable[[str], Optional[Fact]], ...] = (
    course_prerequisite_fact,
    course_credit_fact,
    program_credit_fact,
)


def catalog_fact(query: str) -> Optional[Fact]:
    """The first structured lookup that applies, in CATALOG_LOOKUPS order."""
    return next(
        (fact for fact in (lookup(query) for lookup in CATALOG_LOOKUPS) if fact), None
    )
