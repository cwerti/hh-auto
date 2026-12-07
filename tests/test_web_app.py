from pathlib import Path

from fastapi.testclient import TestClient

from src.web_app import create_app


def test_web_app_core_endpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    app = create_app(base_dir=tmp_path)
    client = TestClient(app)

    # 1. HTML UI page
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "hh-auto-apply" in r_index.text

    # 2. Empty stats
    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    data_stats = r_stats.json()
    assert data_stats["stats"]["total"] == 0
    assert data_stats["stats"]["applied_today"] == 0
    assert data_stats["recent"] == []

    # 3. Config get & save
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert cfg["llm_api_key_set"] is False

    cfg["search"]["queries"] = ["python", "fastapi"]
    cfg["llm_api_key"] = "sk-secret-test-key"
    cfg["llm_base_url"] = "https://api.example.com/v1"
    cfg["llm_model"] = "gpt-4o-mini"

    r_put = client.put("/api/config", json=cfg)
    assert r_put.status_code == 200
    assert r_put.json()["llm_api_key_set"] is True

    # Ensure API key is written to .env and NOT leaked into config.yaml
    yaml_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    env_text = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "sk-secret-test-key" not in yaml_text
    assert "fastapi" in yaml_text
    assert "LLM_API_KEY=sk-secret-test-key" in env_text

    # 4. Resume get & save
    r_res_put = client.put("/api/resume", json={"content": "Python Backend Developer, 3 года"})
    assert r_res_put.status_code == 200
    r_res_get = client.get("/api/resume")
    assert r_res_get.status_code == 200
    assert "Python Backend Developer" in r_res_get.json()["content"]

    # 5. Job status
    r_job = client.get("/api/job/status")
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "idle"

    # 6. Resumes list and selection
    r_resumes = client.get("/api/resumes")
    assert r_resumes.status_code == 200
    assert r_resumes.json()["resumes"] == []

    r_sel = client.put(
        "/api/resumes/select",
        json={"resume_id": "abc123def", "resume_title": "Python Backend Developer"},
    )
    assert r_sel.status_code == 200
    assert r_sel.json()["selected_id"] == "abc123def"
    assert r_sel.json()["selected_title"] == "Python Backend Developer"

    r_resumes_after = client.get("/api/resumes")
    assert r_resumes_after.json()["selected_id"] == "abc123def"
    assert r_resumes_after.json()["selected_title"] == "Python Backend Developer"


def test_browser_applier_has_no_invalid_mixed_text_selector():
    src = Path(__file__).resolve().parent.parent / "src" / "browser_applier.py"
    text = src.read_text(encoding="utf-8")
    assert ', text="' not in text
