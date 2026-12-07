import html
import json

from src.config import FilterConfig
from src.hh_client import (
    _normalize_search_item,
    _normalize_vacancy_detail,
    extract_initial_state,
    matches_filters,
    strip_html,
)


def test_strip_html_cleans_tags_and_entities():
    raw = "<p>Требуется <b>Python</b> &amp; FastAPI разработчик.</p>"
    assert strip_html(raw) == "Требуется Python & FastAPI разработчик."


def test_extract_initial_state_and_normalization():
    payload = {
        "vacancySearchResult": {
            "vacancies": [
                {
                    "vacancyId": 998877,
                    "name": "Python AI Developer",
                    "company": {"visibleName": "AI Lab", "name": "ООО АИ Лаб"},
                    "compensation": {"from": 200000, "to": 300000, "currencyCode": "RUR"},
                    "userTestPresent": True,
                    "closedForApplicants": False,
                    "links": {"desktop": "https://hh.ru/vacancy/998877"},
                }
            ]
        },
        "vacancyView": {
            "vacancyFull": {
                "vacancy": {
                    "vacancyId": 998877,
                    "name": "Python AI Developer",
                    "company": {"name": "AI Lab"},
                    "compensation": {"from": 200000, "currencyCode": "RUR"},
                    "keySkills": ["Python", "FastAPI", "LLM"],
                    "description": "<p>Разработка backend и AI.</p>",
                    "userTestPresent": False,
                }
            }
        },
    }
    encoded = html.escape(json.dumps(payload, ensure_ascii=False))
    page = f'<html><body><template style="display:none" id="HH-Lux-InitialState">{encoded}</template></body></html>'

    state = extract_initial_state(page)
    item = _normalize_search_item(state["vacancySearchResult"]["vacancies"][0], "python")
    assert item["id"] == "998877"
    assert item["employer"]["name"] == "AI Lab"
    assert item["salary"] == {"from": 200000, "to": 300000, "currency": "RUR"}
    assert item["has_test"] is True

    detail = _normalize_vacancy_detail(state["vacancyView"]["vacancyFull"]["vacancy"])
    assert detail["id"] == "998877"
    assert detail["key_skills"] == [{"name": "Python"}, {"name": "FastAPI"}, {"name": "LLM"}]
    assert detail["has_test"] is False


def test_matches_filters_passes_relevant_vacancy():
    filters = FilterConfig(
        include_any_words=["python", "backend", "ai"],
        exclude_words=["1с", "php"],
        skip_with_test=True,
        min_salary_rub=100_000,
    )
    vac = {
        "name": "Backend Python Developer (AI)",
        "archived": False,
        "has_test": False,
        "salary": {"from": 150_000, "to": 220_000, "currency": "RUR"},
        "snippet": {"requirement": "FastAPI, PostgreSQL", "responsibility": "Backend APIs"},
    }
    ok, reason = matches_filters(vac, filters)
    assert ok is True
    assert reason == "ok"


def test_matches_filters_rejects_exclude_words():
    filters = FilterConfig(include_any_words=["python"], exclude_words=["1с", "php"])
    vac = {
        "name": "Программист 1С / Python интеграции",
        "archived": False,
        "has_test": False,
    }
    ok, reason = matches_filters(vac, filters)
    assert ok is False
    assert reason == "exclude_word:1с"


def test_matches_filters_allows_stop_word_in_description_only():
    filters = FilterConfig(include_any_words=["python"], exclude_words=["1с", "php"])
    vac = {
        "name": "Fullstack-разработчик (Python)",
        "description": "<p>Поддержка REST API и интеграция с 1С и внешними сервисами.</p>",
        "archived": False,
        "has_test": False,
    }
    ok, reason = matches_filters(vac, filters)
    assert ok is True
    assert reason == "ok"


def test_matches_filters_rejects_test_archived_and_low_salary():
    filters = FilterConfig(skip_with_test=True, min_salary_rub=150_000)

    assert matches_filters({"name": "Python", "archived": True}, filters) == (False, "archived")
    assert matches_filters({"name": "Python", "has_test": True}, filters) == (False, "has_test")
    assert matches_filters(
        {"name": "Python", "salary": {"from": 80_000, "to": 120_000, "currency": "RUR"}},
        filters,
    ) == (False, "salary_below_150000")


def test_matches_filters_requires_include_word():
    filters = FilterConfig(include_any_words=["python", "ai"])
    ok, reason = matches_filters({"name": "Java Senior Developer"}, filters)
    assert ok is False
    assert reason == "missing_include_word"
