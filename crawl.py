"""Catalog collection: discover the course, program and policy pages and save their
cleaned text.

MasonRAG, AIT 626 Team 1.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from config import COURSES_INDEX_URL, PATHS, POLICIES_INDEX_URL, PROGRAMS_INDEX_URL


def create_http_session() -> requests.Session:
    """A polite HTTP session: three retries with backoff on transient server errors."""
    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry_strategy))
    session.mount("http://", HTTPAdapter(max_retries=retry_strategy))
    session.headers.update(
        {"User-Agent": "Mozilla/5.0 (compatible; MasonRAG-Team1-Academic-Project/1.0)"}
    )
    return session


def clean_catalog_text(content_element: Any) -> str:
    """Catalog content container -> plain text, one cleaned line per visible line."""
    content_copy = BeautifulSoup(str(content_element), "lxml")
    unwanted_selector = (
        "script, style, nav, form, button, noscript, .printoptions, .tabs"
    )
    for unwanted in content_copy.select(unwanted_selector):
        unwanted.decompose()
    visible_lines = content_copy.get_text("\n", strip=True).splitlines()
    cleaned_lines = (re.sub(r"\s+", " ", line).strip() for line in visible_lines)
    return "\n".join(line for line in cleaned_lines if line)


def extract_catalog_page(
    session: requests.Session, url: str, page_type: str
) -> dict[str, Any]:
    """Download and clean one catalog page, keeping the provenance a citation needs."""
    soup = fetch_soup(session, url)

    title_element = soup.select_one("h1")
    title = (
        title_element.get_text(" ", strip=True) if title_element else "Title not found"
    )
    content = (
        soup.select_one("#contentarea")
        or soup.select_one("#content")
        or soup.select_one("main")
    )
    if content is None:
        raise ValueError(f"Main content was not found for {url}")

    body_text = clean_catalog_text(content)
    if len(body_text) < 100:
        raise ValueError(f"Too little text was extracted from {url}")

    return {
        "title": title,
        "url": url,
        "page_type": page_type,
        "body_text": body_text,
        "crawl_date": date.today().isoformat(),
        "character_count": len(body_text),
        "word_count": len(body_text.split()),
        "text_hash": hashlib.sha256(body_text.encode("utf-8")).hexdigest(),
    }


def fetch_soup(session: requests.Session, url: str) -> BeautifulSoup:
    response = session.get(url, timeout=45)
    response.raise_for_status()
    return BeautifulSoup(response.text, "lxml")


def course_subject_url(link: Any) -> Optional[str]:
    """The normalized /courses/<subject>/ URL behind a link; None for any other link."""
    parsed = urlparse(urljoin(COURSES_INDEX_URL, link["href"]))
    if not re.fullmatch(r"/courses/[a-z0-9-]+/", parsed.path, re.IGNORECASE):
        return None
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def discover_course_urls(session: requests.Session) -> pd.DataFrame:
    links = fetch_soup(session, COURSES_INDEX_URL).select("a[href]")
    subject_by_url = {
        course_subject_url(link): link.get_text(" ", strip=True)
        for link in links
        if course_subject_url(link)
    }
    rows = [
        {"subject": subject, "url": url, "page_type": "course"}
        for url, subject in subject_by_url.items()
    ]
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)


def program_record(item: Any) -> Optional[dict[str, str]]:
    """One li.item of the programs index -> title, URL, keywords; None if incomplete."""
    link = item.select_one("a[href]")
    title_element = item.select_one(".title")
    if link is None or title_element is None:
        return None
    url = urljoin(PROGRAMS_INDEX_URL, link["href"])
    if urlparse(url).netloc != "catalog.gmu.edu":
        return None
    keywords = [
        keyword.get_text(" ", strip=True) for keyword in item.select(".keyword")
    ]
    return {
        "program_title": title_element.get_text(" ", strip=True),
        "url": url,
        "page_type": "program",
        "catalog_keywords": " | ".join(filter(None, keywords)),
    }


def discover_program_urls(session: requests.Session) -> pd.DataFrame:
    items = fetch_soup(session, PROGRAMS_INDEX_URL).select("li.item")
    records = [record for record in map(program_record, items) if record]
    return (
        pd.DataFrame(records)
        .drop_duplicates(subset=["url"])
        .sort_values("program_title")
        .reset_index(drop=True)
    )


def policy_record(link: Any) -> Optional[dict[str, Any]]:
    """One sitemap link -> AP number, title and URL; None unless it is AP.1 to AP.7."""
    title_source = link.select_one(".title") or link
    title = title_source.get_text(" ", strip=True)
    match = re.match(r"AP\.(\d+)\b", title)
    if not match or not 1 <= int(match.group(1)) <= 7:
        return None
    return {
        "policy_number": int(match.group(1)),
        "policy_title": title,
        "url": urljoin(POLICIES_INDEX_URL, link["href"]),
        "page_type": "policy",
    }


def discover_policy_urls(session: requests.Session) -> pd.DataFrame:
    links = fetch_soup(session, POLICIES_INDEX_URL).select("#sitemap a[href]")
    records = [record for record in map(policy_record, links) if record]
    return (
        pd.DataFrame(records)
        .drop_duplicates(subset=["url"])
        .sort_values("policy_number")
        .reset_index(drop=True)
    )


def index_fields(row: pd.Series, page_type: str) -> dict[str, Any]:
    """The fields a page carries over from the index that listed it."""
    if page_type == "program":
        return {
            "index_title": row.get("program_title", ""),
            "catalog_keywords": row.get("catalog_keywords", ""),
        }
    if page_type == "policy":
        return {
            "policy_number": int(row["policy_number"]),
            "index_title": row.get("policy_title", ""),
        }
    return {}


def crawl_table(
    table: pd.DataFrame,
    page_type: str,
    output_file: Path,
    delay_seconds: float = 0.5,
) -> pd.DataFrame:
    """Crawl a URL table; resume from the JSONL already on disk and checkpoint every
    ten pages. The loop is the one place the crawler keeps state: what is done so far.
    """
    session = create_http_session()
    if output_file.exists():
        existing = pd.read_json(output_file, lines=True)
        records = existing.to_dict(orient="records")
        completed = set(existing["url"])
    else:
        records, completed = [], set()

    errors = []
    pending = tqdm(
        table.iterrows(), total=len(table), desc=f"Crawling {page_type} pages"
    )
    for _, row in pending:
        url = row["url"]
        if url in completed:
            continue
        try:
            page = extract_catalog_page(session, url, page_type)
            records.append({**page, **index_fields(row, page_type)})
            completed.add(url)
        except (
            Exception
        ) as exc:  # keep the crawl alive; failures are reported at the end
            errors.append({"url": url, "error": str(exc)})

        if len(records) % 10 == 0:
            checkpoint = pd.DataFrame(records)
            checkpoint.to_json(
                output_file, orient="records", lines=True, force_ascii=False
            )
        time.sleep(delay_seconds)

    result = pd.DataFrame(records)
    result.to_json(output_file, orient="records", lines=True, force_ascii=False)
    result.to_csv(output_file.with_suffix(".csv"), index=False)
    if errors:
        errors_file = PATHS.raw / f"{page_type}_crawl_errors.csv"
        pd.DataFrame(errors).to_csv(errors_file, index=False)
    return result


def crawl_catalog() -> None:
    """Discover and crawl the three page families: course subjects, programs, policies
    AP.1-AP.7.
    """
    PATHS.ensure()
    session = create_http_session()
    courses = discover_course_urls(session)
    programs = discover_program_urls(session)
    policies = discover_policy_urls(session)

    courses.to_csv(PATHS.raw / "course_subject_urls.csv", index=False)
    programs.to_csv(PATHS.raw / "program_urls.csv", index=False)
    policies.to_csv(PATHS.raw / "policy_urls.csv", index=False)

    course_pages = crawl_table(courses, "course", PATHS.raw / "gmu_course_pages.jsonl")
    program_pages = crawl_table(
        programs, "program", PATHS.raw / "gmu_program_pages.jsonl"
    )
    policy_pages = crawl_table(policies, "policy", PATHS.raw / "gmu_policy_pages.jsonl")

    print(f"Course pages: {len(course_pages)}")
    print(f"Program pages: {len(program_pages)}")
    print(f"Policy pages: {len(policy_pages)}")
