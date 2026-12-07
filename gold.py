"""The gold question set: 100 questions, 25 course, 25 program, 25 policy and 25
unanswerable, split 20 development / 80 test. The draft is generated from the catalog
text; created_by and verified_by are filled in by hand.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Optional

import pandas as pd

from chunking import load_master_pages
from config import PATHS, REFUSAL_TEXT
from facts import (
    course_entries,
    credit_sentence,
    first_occurrences,
    nonblank_lines,
    program_totals,
)

UNANSWERABLE_QUESTIONS = [
    "How much does a student parking permit cost today?",
    "What time does the Fairfax campus shuttle arrive tomorrow?",
    "Which dining hall is serving pizza tonight?",
    "What is the current temperature on the Fairfax campus?",
    "Who is teaching AIT 626 next semester?",
    "How many seats remain in AIT 626 this semester?",
    "What is my personal GPA?",
    "Which courses have I already completed?",
    "Will my transfer-credit petition be approved?",
    "What is the balance on my student account?",
    "Where is my academic advisor today?",
    "What is the current wait-list position for my course?",
    "Which campus parking garage has open spaces right now?",
    "When is my individual tuition payment due?",
    "What food is available at Southside right now?",
    "What is the score of today's Mason basketball game?",
    "Will tomorrow's classes be cancelled because of weather?",
    "What is my Mason NetID password?",
    "Which professor gives the easiest grades?",
    "What internship should I personally choose?",
    "What is the current price of a textbook at the bookstore?",
    "Can you reserve a library study room for me?",
    "What assignments are due in my Canvas courses tonight?",
    "When will my financial-aid refund reach my bank account?",
    "What is the live location of the Mason shuttle?",
]


def gold_row(
    question: str, answer: str, url: str, question_type: str
) -> dict[str, Any]:
    return {
        "question": question,
        "reference_answer": answer,
        "source_url": url,
        "question_type": question_type,
        "answerable": question_type != "unanswerable",
    }


def course_gold_rows(master: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        gold_row(
            f"How many credits is {code}?",
            credit_sentence(code, entry),
            entry["url"],
            "course",
        )
        for code, entry in course_entries(master).items()
        if entry["credits"]
    ]


def program_gold_rows(master: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        gold_row(
            f"How many total credits are required for {fact['title']}?",
            f"{fact['title']} requires {fact['credits']} total credits.",
            fact["url"],
            "program",
        )
        for fact in program_totals(master)
    ]


SECTION_HEADING = re.compile(r"^(AP\.\d+(?:\.\d+)+)\s*(.*)$")


def is_body_line(line: str) -> bool:
    return not SECTION_HEADING.match(line)


def section_answer(lines_after_heading: list[str], word_budget: int = 45) -> str:
    """The section's lines up to the next heading, cut where the word budget is met."""
    body = list(itertools.takewhile(is_body_line, lines_after_heading))
    running_words = itertools.accumulate(len(line.split()) for line in body)
    enough = next(
        (
            index + 1
            for index, total in enumerate(running_words)
            if total >= word_budget
        ),
        len(body),
    )
    return " ".join(body[:enough]).strip()


def policy_section_row(
    page: Any, lines: list[str], index: int
) -> Optional[tuple[str, dict[str, Any]]]:
    """(section, gold row) for the heading at lines[index]; None if absent or short."""
    match = SECTION_HEADING.match(lines[index])
    if not match:
        return None
    section, title = match.group(1), match.group(2).strip(" :-")
    answer = section_answer(lines[index + 1 :])
    if len(answer.split()) < 8:
        return None
    topic = title or "this policy"
    question = f"According to {section}, what does the GMU catalog state about {topic}?"
    return section, gold_row(
        question, " ".join(answer.split()[:60]), page.url, "policy"
    )


def page_policy_rows(page: Any) -> list[tuple[str, dict[str, Any]]]:
    lines = nonblank_lines(page.body_text)
    candidates = (policy_section_row(page, lines, index) for index in range(len(lines)))
    return [candidate for candidate in candidates if candidate]


def policy_gold_rows(master: pd.DataFrame) -> list[dict[str, Any]]:
    """One question per numbered AP section whose first lines hold at least eight
    words; the first page that states a section wins.
    """
    policy_pages = master[master["page_type"] == "policy"].itertuples(index=False)
    rows = (row for page in policy_pages for row in page_policy_rows(page))
    return list(first_occurrences(rows).values())


def make_gold_dataset() -> pd.DataFrame:
    """A 100-row draft, 25 per type with the first 5 of each in the development split,
    to verify.
    """
    master = load_master_pages()
    categories = {
        "course": course_gold_rows(master)[:25],
        "program": program_gold_rows(master)[:25],
        "policy": policy_gold_rows(master)[:25],
        "unanswerable": [
            gold_row(question, REFUSAL_TEXT, "", "unanswerable")
            for question in UNANSWERABLE_QUESTIONS
        ],
    }
    too_few = {name: len(rows) for name, rows in categories.items() if len(rows) < 25}
    if too_few:
        raise ValueError(
            f"Fewer than 25 questions for {too_few}; manual additions required"
        )

    gold = pd.DataFrame(
        {
            **row,
            "created_by": "AUTO-DRAFT - ASSIGN AFTER MANUAL REVIEW",
            "verified_by": "REVIEW REQUIRED",
            "split": "development" if index < 5 else "test",
        }
        for rows in categories.values()
        for index, row in enumerate(rows)
    )
    gold.insert(0, "question_id", [f"Q{i:03d}" for i in range(1, len(gold) + 1)])
    gold.to_csv(PATHS.gold, index=False)
    print(f"Saved {len(gold)} draft questions to {PATHS.gold}")
    print(
        "Each teammate verifies the other teammate's rows "
        "and fills created_by and verified_by."
    )
    return gold


def load_gold() -> pd.DataFrame:
    return pd.read_csv(PATHS.gold).fillna("")
