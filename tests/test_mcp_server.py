import asyncio
from unittest.mock import patch

from src.mcp_server import create_mcp_server
from src.service import HHService


def test_hh_service_config_resume_and_stats(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    svc = HHService(base_dir=tmp_path)

    cfg = svc.get_config()
    assert cfg["llm_api_key_set"] is False
    assert "python" in cfg["search"]["queries"]

    updated = svc.update_config(
        queries=["python", "ai engineer"],
        exclude_words=["1с"],
        max_per_day=25,
    )
    assert updated["search"]["queries"] == ["python", "ai engineer"]
    assert updated["filters"]["exclude_words"] == ["1с"]
    assert updated["apply"]["max_per_day"] == 25

    res_save = svc.update_resume_text("Python Backend Engineer, FastAPI, PostgreSQL")
    assert res_save["ok"] is True
    assert "FastAPI" in svc.get_resume_text()

    sel = svc.select_hh_resume(resume_id="res123", resume_title="Python Backend")
    assert sel["selected_id"] == "res123"
    assert sel["selected_title"] == "Python Backend"

    resumes = svc.list_hh_resumes(sync=False)
    assert resumes["selected_id"] == "res123"
    assert resumes["resumes"] == []

    stats = svc.get_stats()
    assert stats["stats"]["total"] == 0
    assert stats["stats"]["max_per_day"] == 25


def test_hh_service_apply_dry_run_with_mocked_hh(tmp_path):
    svc = HHService(base_dir=tmp_path)
    svc.select_hh_resume(resume_id="res999", resume_title="AI Developer")

    fake_detail = {
        "id": "555111",
        "name": "Python AI Engineer",
        "employer": {"name": "TechCorp"},
        "salary": {"from": 200000, "to": None, "currency": "RUR"},
        "alternate_url": "https://hh.ru/vacancy/555111",
        "description": "<p>FastAPI and LLM agents</p>",
        "key_skills": [{"name": "Python"}, {"name": "FastAPI"}],
        "has_test": False,
        "archived": False,
    }

    with patch("src.service.HHPublicClient.get_vacancy_detail", return_value=fake_detail):
        res = svc.apply_to_vacancy(vacancy_id="555111", dry_run=True)

    assert res["status"] == "dry_run"
    assert res["vacancy_id"] == "555111"
    assert res["resume_id"] == "res999"
    assert res["resume_title"] == "AI Developer"
    assert "Python AI Engineer" in res["cover_letter"]
    # dry_run must not persist to SQLite
    assert svc.get_stats()["stats"]["total"] == 0


def test_mcp_server_registers_all_eleven_tools(tmp_path):
    mcp = create_mcp_server(base_dir=tmp_path)
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    expected = {
        "hh_search_vacancies",
        "hh_get_vacancy",
        "hh_generate_cover_letter",
        "hh_apply_vacancy",
        "hh_list_resumes",
        "hh_select_resume",
        "hh_get_stats",
        "hh_get_config",
        "hh_update_config",
        "hh_get_resume_text",
        "hh_update_resume_text",
    }
    assert expected.issubset(names)
    assert len(names) == 11
