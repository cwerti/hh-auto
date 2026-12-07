from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.browser_applier import BrowserApplier

from src.config import (
    AppConfig,
    ApplyConfig,
    FilterConfig,
    LLMConfig,
    SearchConfig,
    load_config,
    save_config,
    save_env,
    save_resume_text,
)
from src.hh_client import HHPublicClient, format_salary, matches_filters
from src.llm import CoverLetterGenerator
from src.storage import ApplicationStorage
from src.web_runner import JobManager


class ConfigUpdatePayload(BaseModel):
    search: SearchConfig
    filters: FilterConfig
    apply: ApplyConfig
    llm: LLMConfig
    llm_api_key: Optional[str] = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"


class ResumePayload(BaseModel):
    content: str


class PreviewLetterPayload(BaseModel):
    vacancy_id: str


class ApplyPayload(BaseModel):
    vacancy_ids: list[str] = Field(min_length=1)
    custom_letters: dict[str, str] = Field(default_factory=dict)


class ResolvePayload(BaseModel):
    proceed: bool


class SelectResumePayload(BaseModel):
    resume_id: Optional[str] = None
    resume_title: Optional[str] = None


def create_app(base_dir: Path | None = None) -> FastAPI:
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    config_path = root / "config.yaml"
    env_path = root / ".env"
    resume_path = root / "resume.txt"
    db_path = root / "data" / "applications.db"
    resumes_cache_path = root / "data" / "hh_resumes.json"
    profile_dir = root / "data" / "browser_profile"
    index_html_path = Path(__file__).resolve().parent / "static" / "index.html"

    app = FastAPI(title="hh-auto-apply UI", version="0.1.0")
    job_manager = JobManager(profile_dir=profile_dir)

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        if not index_html_path.exists():
            raise HTTPException(status_code=500, detail="Файл интерфейса index.html не найден.")
        return HTMLResponse(index_html_path.read_text(encoding="utf-8"))

    @app.get("/api/stats")
    def get_stats(status: Optional[str] = None, limit: int = 100) -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        with ApplicationStorage(db_path) as storage:
            stats = storage.get_stats()
            recent = storage.get_recent(limit=limit, status=status or None)
        stats["max_per_day"] = cfg.apply.max_per_day
        return {"stats": stats, "recent": recent}

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        return {
            "search": cfg.search.model_dump(),
            "filters": cfg.filters.model_dump(),
            "apply": cfg.apply.model_dump(),
            "llm": cfg.llm.model_dump(),
            "llm_base_url": cfg.llm_base_url,
            "llm_model": cfg.llm_model,
            "llm_api_key_set": bool(cfg.llm_api_key),
        }

    @app.put("/api/config")
    def update_config(payload: ConfigUpdatePayload) -> dict[str, Any]:
        cfg = AppConfig(
            search=payload.search,
            filters=payload.filters,
            apply=payload.apply,
            llm=payload.llm,
            llm_base_url=payload.llm_base_url,
            llm_model=payload.llm_model,
        )
        save_config(cfg, config_path)
        save_env(
            api_key=payload.llm_api_key,
            base_url=payload.llm_base_url,
            model=payload.llm_model,
            env_path=env_path,
        )
        refreshed = load_config(config_path, env_path)
        return {
            "ok": True,
            "llm_api_key_set": bool(refreshed.llm_api_key),
        }

    @app.get("/api/resume")
    def get_resume() -> dict[str, str]:
        if not resume_path.exists():
            return {"content": ""}
        return {"content": resume_path.read_text(encoding="utf-8")}

    @app.put("/api/resume")
    def update_resume(payload: ResumePayload) -> dict[str, bool]:
        save_resume_text(payload.content, resume_path)
        return {"ok": True}

    def _read_resumes_cache() -> list[dict[str, str]]:
        if not resumes_cache_path.exists():
            return []
        try:
            data = json.loads(resumes_cache_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:  # noqa: BLE001
            pass
        return []

    @app.get("/api/resumes")
    def get_hh_resumes() -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        return {
            "resumes": _read_resumes_cache(),
            "selected_id": cfg.apply.resume_id,
            "selected_title": cfg.apply.resume_title,
        }

    @app.post("/api/resumes/sync")
    def sync_hh_resumes() -> dict[str, Any]:
        if job_manager.is_busy():
            raise HTTPException(
                status_code=409,
                detail="Дождитесь завершения активной браузерной задачи перед загрузкой резюме.",
            )
        try:
            with BrowserApplier(profile_dir=profile_dir) as applier:
                resumes = applier.fetch_resumes()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resumes_cache_path.parent.mkdir(parents=True, exist_ok=True)
        resumes_cache_path.write_text(
            json.dumps(resumes, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        cfg = load_config(config_path, env_path)
        return {
            "resumes": resumes,
            "selected_id": cfg.apply.resume_id,
            "selected_title": cfg.apply.resume_title,
        }

    @app.put("/api/resumes/select")
    def select_hh_resume(payload: SelectResumePayload) -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        cfg.apply.resume_id = (payload.resume_id or "").strip() or None
        cfg.apply.resume_title = (payload.resume_title or "").strip() or None
        save_config(cfg, config_path)
        return {
            "ok": True,
            "selected_id": cfg.apply.resume_id,
            "selected_title": cfg.apply.resume_title,
        }

    @app.post("/api/search")
    def search_vacancies() -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        try:
            with HHPublicClient() as hh:
                raw_vacancies = hh.search_all(cfg.search)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Ошибка поиска на hh.ru: {exc}") from exc

        filtered: list[dict[str, Any]] = []
        rejected_reasons: dict[str, int] = {}

        with ApplicationStorage(db_path) as storage:
            for vac in raw_vacancies:
                vid = str(vac.get("id") or "")
                if storage.is_processed(vid):
                    rejected_reasons["already_in_db"] = rejected_reasons.get("already_in_db", 0) + 1
                    continue
                ok, reason = matches_filters(vac, cfg.filters)
                if not ok:
                    rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                    continue
                filtered.append(vac)

        job_manager.set_candidates(filtered)
        candidates_view = [
            {
                "id": str(v["id"]),
                "name": v.get("name") or "Без названия",
                "company": (v.get("employer") or {}).get("name") or "—",
                "salary": format_salary(v.get("salary")),
                "url": v.get("alternate_url") or f"https://hh.ru/vacancy/{v['id']}",
                "query": v.get("_matched_query") or "",
            }
            for v in filtered
        ]

        return {
            "total_found": len(raw_vacancies),
            "filtered_count": len(filtered),
            "rejected_reasons": rejected_reasons,
            "candidates": candidates_view,
        }

    @app.post("/api/preview-letter")
    def preview_letter(payload: PreviewLetterPayload) -> dict[str, Any]:
        cfg = load_config(config_path, env_path)
        resume_text = ""
        if resume_path.exists():
            lines = [
                line
                for line in resume_path.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("#")
            ]
            resume_text = "\n".join(lines).strip()

        try:
            with HHPublicClient() as hh:
                detail = hh.get_vacancy_detail(payload.vacancy_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Не удалось загрузить вакансию: {exc}") from exc

        title = detail.get("name") or "вакансия"
        company = (detail.get("employer") or {}).get("name") or "компания"
        used_llm = False
        letter = ""
        llm_error = None

        if cfg.apply.use_llm_cover_letter and cfg.llm_api_key:
            try:
                generator = CoverLetterGenerator(
                    api_key=cfg.llm_api_key,
                    base_url=cfg.llm_base_url,
                    model=cfg.llm_model,
                    llm_cfg=cfg.llm,
                )
                letter = generator.generate(detail, resume_text)
                used_llm = bool(letter)
            except Exception as exc:  # noqa: BLE001
                llm_error = str(exc)

        if not letter:
            letter = cfg.apply.fallback_cover_letter.format(title=title, company=company).strip()

        return {
            "vacancy_id": str(payload.vacancy_id),
            "title": title,
            "company": company,
            "cover_letter": letter,
            "used_llm": used_llm,
            "llm_error": llm_error,
        }

    @app.post("/api/login")
    def start_login() -> dict[str, bool]:
        try:
            job_manager.start_login()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True}

    @app.post("/api/apply")
    def start_apply(payload: ApplyPayload) -> dict[str, bool]:
        try:
            job_manager.start_apply(
                vacancy_ids=payload.vacancy_ids,
                custom_letters=payload.custom_letters,
                config_path=config_path,
                env_path=env_path,
                resume_path=resume_path,
                db_path=db_path,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @app.get("/api/job/status")
    def get_job_status(since: int = 0) -> dict[str, Any]:
        return job_manager.snapshot(since_log_id=since)

    @app.post("/api/job/resolve")
    def resolve_intervention(payload: ResolvePayload) -> dict[str, bool]:
        ok = job_manager.resolve_intervention(payload.proceed)
        if not ok:
            raise HTTPException(status_code=400, detail="Нет активного ожидания действия пользователя.")
        return {"ok": True}

    @app.post("/api/job/stop")
    def stop_job() -> dict[str, bool]:
        return {"ok": job_manager.request_stop()}

    return app
