from __future__ import annotations

import html
import json
import re
import time
from typing import Any

import httpx

from src.config import FilterConfig, SearchConfig

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_INITIAL_STATE_RE = re.compile(
    r'<template[^>]*id="HH-Lux-InitialState"[^>]*>(.*?)</template>',
    re.S,
)


def strip_html(raw_html: str | None) -> str:
    """Remove HTML tags and unescape HTML entities cleanly."""
    if not raw_html:
        return ""
    text = _TAG_RE.sub(" ", raw_html)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def format_salary(salary: dict[str, Any] | None) -> str:
    """Format normalized salary object for human display."""
    if not salary:
        return "не указана"
    sal_from = salary.get("from")
    sal_to = salary.get("to")
    currency = salary.get("currency") or ""
    if sal_from and sal_to:
        return f"{sal_from}–{sal_to} {currency}".strip()
    if sal_from:
        return f"от {sal_from} {currency}".strip()
    if sal_to:
        return f"до {sal_to} {currency}".strip()
    return "не указана"


def extract_initial_state(page_html: str) -> dict[str, Any]:
    """Extract and parse JSON payload from hh.ru HH-Lux-InitialState template."""
    match = _INITIAL_STATE_RE.search(page_html)
    if not match:
        raise RuntimeError(
            "Не удалось извлечь данные вакансий (HH-Lux-InitialState не найден — "
            "возможно, hh.ru показал капчу или изменил разметку)."
        )
    unescaped = html.unescape(match.group(1))
    return json.loads(unescaped)


def _normalize_compensation(comp: dict[str, Any] | None) -> dict[str, Any] | None:
    if not comp or not isinstance(comp, dict):
        return None
    sal_from = comp.get("from")
    sal_to = comp.get("to")
    currency = comp.get("currencyCode") or comp.get("currency") or ""
    if sal_from is None and sal_to is None:
        return None
    return {
        "from": sal_from,
        "to": sal_to,
        "currency": currency,
    }


def _normalize_search_item(raw: dict[str, Any], query: str) -> dict[str, Any]:
    vid = str(raw.get("vacancyId") or raw.get("id") or "")
    company = raw.get("company") or {}
    company_name = company.get("visibleName") or company.get("name") or "—"
    links = raw.get("links") or {}
    alternate_url = links.get("desktop") or (f"https://hh.ru/vacancy/{vid}" if vid else "")
    return {
        "id": vid,
        "name": raw.get("name") or "",
        "employer": {"name": company_name},
        "salary": _normalize_compensation(raw.get("compensation")),
        "alternate_url": alternate_url,
        "has_test": bool(raw.get("userTestPresent") or raw.get("hasTest")),
        "archived": bool(raw.get("closedForApplicants") or raw.get("archived")),
        "snippet": raw.get("snippet") or {},
        "_matched_query": query,
    }


def _normalize_vacancy_detail(raw: dict[str, Any]) -> dict[str, Any]:
    vid = str(raw.get("vacancyId") or raw.get("id") or "")
    company = raw.get("company") or {}
    company_name = company.get("visibleName") or company.get("name") or "—"
    raw_skills = raw.get("keySkills") or []
    key_skills = [
        {"name": s} if isinstance(s, str) else s
        for s in raw_skills
        if isinstance(s, (str, dict))
    ]
    return {
        "id": vid,
        "name": raw.get("name") or "",
        "employer": {"name": company_name},
        "salary": _normalize_compensation(raw.get("compensation")),
        "alternate_url": f"https://hh.ru/vacancy/{vid}" if vid else "",
        "description": raw.get("description") or "",
        "key_skills": key_skills,
        "has_test": bool(raw.get("userTestPresent") or raw.get("showSkillsSurvey")),
        "archived": bool(raw.get("closedForApplicants") or (raw.get("status") == "ARCHIVED")),
    }


def _vacancy_searchable_text(vacancy: dict[str, Any]) -> str:
    snippet = vacancy.get("snippet") or {}
    skills = vacancy.get("key_skills") or []
    skills_str = " ".join(s.get("name", "") for s in skills if isinstance(s, dict))
    parts = [
        vacancy.get("name") or "",
        strip_html(snippet.get("requirement")),
        strip_html(snippet.get("responsibility")),
        strip_html(vacancy.get("description")),
        skills_str,
    ]
    return " ".join(parts).lower()


def _contains_word(text: str, word: str) -> bool:
    w = word.strip().lower()
    if not w:
        return False
    pattern = rf"(?<!\w){re.escape(w)}(?!\w)"
    return re.search(pattern, text) is not None


def matches_filters(vacancy: dict[str, Any], filters: FilterConfig) -> tuple[bool, str]:
    """Check whether a vacancy passes all configured filters.

    Returns (passed, reason). When passed is True, reason is "ok".
    """
    if vacancy.get("archived"):
        return False, "archived"

    if filters.skip_with_test and vacancy.get("has_test"):
        return False, "has_test"

    title_text = (vacancy.get("name") or "").lower()
    for stop_word in filters.exclude_words:
        if _contains_word(title_text, stop_word):
            return False, f"exclude_word:{stop_word}"

    text = _vacancy_searchable_text(vacancy)

    if filters.include_any_words:
        if not any(_contains_word(text, kw) for kw in filters.include_any_words):
            return False, "missing_include_word"

    if filters.min_salary_rub is not None:
        salary = vacancy.get("salary")
        if salary and (salary.get("currency") in ("RUR", "RUB")):
            upper_or_lower = salary.get("to") or salary.get("from")
            if upper_or_lower is not None and upper_or_lower < filters.min_salary_rub:
                return False, f"salary_below_{filters.min_salary_rub}"

    return True, "ok"


class HHPublicClient:
    """Read-only client for public hh.ru web search and vacancy pages (no API token required)."""

    BASE_URL = "https://hh.ru"

    def __init__(
        self,
        timeout: float = 25.0,
        request_pause_sec: float = 0.8,
        user_agent: str = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
    ) -> None:
        self.request_pause_sec = request_pause_sec
        self._client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HHPublicClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get_state(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(3):
            resp = self._client.get(path, params=params)
            if resp.status_code == 429:
                wait = 2.0 * (attempt + 1)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return extract_initial_state(resp.text)
        resp.raise_for_status()
        return {}

    def search_query(self, query: str, search_cfg: SearchConfig) -> list[dict[str, Any]]:
        """Fetch vacancies for a single query across configured pages."""
        items: list[dict[str, Any]] = []
        for page in range(search_cfg.max_pages_per_query):
            params: dict[str, Any] = {
                "text": query,
                "page": page,
                "items_on_page": search_cfg.per_page,
                "search_period": search_cfg.period_days,
                "order_by": "publication_time",
            }
            if search_cfg.area is not None:
                params["area"] = search_cfg.area
            if search_cfg.schedule:
                params["schedule"] = search_cfg.schedule
            if search_cfg.experience:
                params["experience"] = search_cfg.experience
            if search_cfg.search_field:
                params["search_field"] = search_cfg.search_field

            state = self._get_state("/search/vacancy", params=params)
            sr = state.get("vacancySearchResult") or {}
            raw_items = sr.get("vacancies") or []
            for raw in raw_items:
                norm = _normalize_search_item(raw, query)
                if norm["id"]:
                    items.append(norm)

            paging = sr.get("paging") or {}
            next_info = paging.get("next") or {}
            if not raw_items or next_info.get("disabled", True):
                break
            time.sleep(self.request_pause_sec)

        return items

    def search_all(self, search_cfg: SearchConfig) -> list[dict[str, Any]]:
        """Search all configured queries and deduplicate vacancies by ID."""
        seen: dict[str, dict[str, Any]] = {}
        for idx, query in enumerate(search_cfg.queries):
            if idx > 0:
                time.sleep(self.request_pause_sec)
            for item in self.search_query(query, search_cfg):
                vid = str(item.get("id") or "")
                if vid and vid not in seen:
                    seen[vid] = item
        return list(seen.values())

    def get_vacancy_detail(self, vacancy_id: str) -> dict[str, Any]:
        """Fetch full vacancy details including full description and key_skills."""
        time.sleep(self.request_pause_sec)
        state = self._get_state(f"/vacancy/{vacancy_id}")
        raw_vacancy = ((state.get("vacancyView") or {}).get("vacancyFull") or {}).get("vacancy") or {}
        if not raw_vacancy:
            return {"id": str(vacancy_id), "name": "", "employer": {"name": "—"}, "description": "", "key_skills": []}
        return _normalize_vacancy_detail(raw_vacancy)
