from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.browser_applier import BrowserApplier
from src.config import (
    AppConfig,
    load_config,
    load_resume_text,
    save_config,
    save_resume_text,
)
from src.hh_client import HHPublicClient, format_salary, matches_filters, strip_html
from src.llm import CoverLetterGenerator, answer_question_heuristic
from src.storage import ApplicationStorage


def _resolve_root(base_dir: Path | None) -> Path:
    if base_dir is not None:
        return Path(base_dir)
    env_dir = os.getenv("HH_AUTO_APPLY_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent


class HHService:
    """High-level service layer for hh-auto-apply operations (used by MCP and agents)."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.root = _resolve_root(base_dir)
        self.config_path = self.root / "config.yaml"
        self.env_path = self.root / ".env"
        self.resume_path = self.root / "resume.txt"
        self.db_path = self.root / "data" / "applications.db"
        self.resumes_cache_path = self.root / "data" / "hh_resumes.json"
        self.profile_dir = self.root / "data" / "browser_profile"

    def _load_cfg(self) -> AppConfig:
        return load_config(self.config_path, self.env_path)

    def _make_generator(self, cfg: AppConfig) -> CoverLetterGenerator | None:
        if cfg.apply.use_llm_cover_letter and cfg.llm_api_key:
            return CoverLetterGenerator(
                api_key=cfg.llm_api_key,
                base_url=cfg.llm_base_url,
                model=cfg.llm_model,
                llm_cfg=cfg.llm,
            )
        return None

    def search_vacancies(
        self,
        *,
        queries: list[str] | None = None,
        schedule: str | None = None,
        experience: str | None = None,
        area: int | None = None,
        period_days: int | None = None,
        limit: int = 20,
        include_processed: bool = False,
    ) -> dict[str, Any]:
        cfg = self._load_cfg()
        search_cfg = cfg.search.model_copy()
        if queries is not None:
            search_cfg.queries = [q.strip() for q in queries if q.strip()]
        if schedule is not None:
            search_cfg.schedule = schedule or None
        if experience is not None:
            search_cfg.experience = experience or None
        if area is not None:
            search_cfg.area = area
        if period_days is not None:
            search_cfg.period_days = period_days

        with HHPublicClient() as hh:
            raw_vacancies = hh.search_all(search_cfg)

        filtered: list[dict[str, Any]] = []
        rejected_reasons: dict[str, int] = {}

        with ApplicationStorage(self.db_path) as storage:
            for vac in raw_vacancies:
                vid = str(vac.get("id") or "")
                if not include_processed and storage.is_processed(vid):
                    rejected_reasons["already_in_db"] = rejected_reasons.get("already_in_db", 0) + 1
                    continue
                ok, reason = matches_filters(vac, cfg.filters)
                if not ok:
                    rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                    continue
                filtered.append(vac)

        selected = filtered[: max(1, limit)] if limit > 0 else filtered
        vacancies = [
            {
                "id": str(v["id"]),
                "name": v.get("name") or "Без названия",
                "company": (v.get("employer") or {}).get("name") or "—",
                "salary": format_salary(v.get("salary")),
                "url": v.get("alternate_url") or f"https://hh.ru/vacancy/{v['id']}",
                "query": v.get("_matched_query") or "",
            }
            for v in selected
        ]

        return {
            "total_found": len(raw_vacancies),
            "filtered_count": len(filtered),
            "rejected_reasons": rejected_reasons,
            "vacancies": vacancies,
        }

    def get_vacancy_details(self, vacancy_id: str) -> dict[str, Any]:
        with HHPublicClient() as hh:
            detail = hh.get_vacancy_detail(str(vacancy_id))
        skills = [s.get("name", "") for s in (detail.get("key_skills") or []) if isinstance(s, dict)]
        return {
            "id": str(detail.get("id") or vacancy_id),
            "name": detail.get("name") or "",
            "company": (detail.get("employer") or {}).get("name") or "—",
            "salary": format_salary(detail.get("salary")),
            "url": detail.get("alternate_url") or f"https://hh.ru/vacancy/{vacancy_id}",
            "key_skills": [s for s in skills if s],
            "description_text": strip_html(detail.get("description")),
            "has_test": bool(detail.get("has_test")),
            "archived": bool(detail.get("archived")),
        }

    def generate_cover_letter(self, vacancy_id: str) -> dict[str, Any]:
        cfg = self._load_cfg()
        resume_text = load_resume_text(self.resume_path)
        with HHPublicClient() as hh:
            detail = hh.get_vacancy_detail(str(vacancy_id))

        title = detail.get("name") or "вакансия"
        company = (detail.get("employer") or {}).get("name") or "компания"
        used_llm = False
        llm_error: str | None = None
        letter = ""

        generator = self._make_generator(cfg)
        if generator is not None:
            try:
                letter = generator.generate(detail, resume_text)
                used_llm = bool(letter)
            except Exception as exc:  # noqa: BLE001
                llm_error = str(exc)

        if not letter:
            letter = cfg.apply.fallback_cover_letter.format(title=title, company=company).strip()

        return {
            "vacancy_id": str(vacancy_id),
            "title": title,
            "company": company,
            "cover_letter": letter,
            "used_llm": used_llm,
            "llm_error": llm_error,
        }

    def _read_resumes_cache(self) -> list[dict[str, str]]:
        if not self.resumes_cache_path.exists():
            return []
        try:
            data = json.loads(self.resumes_cache_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:  # noqa: BLE001
            pass
        return []

    def list_hh_resumes(self, *, sync: bool = False) -> dict[str, Any]:
        cfg = self._load_cfg()
        if sync:
            with BrowserApplier(profile_dir=self.profile_dir) as applier:
                resumes = applier.fetch_resumes()
            self.resumes_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.resumes_cache_path.write_text(
                json.dumps(resumes, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            resumes = self._read_resumes_cache()

        return {
            "resumes": resumes,
            "selected_id": cfg.apply.resume_id,
            "selected_title": cfg.apply.resume_title,
        }

    def select_hh_resume(
        self,
        *,
        resume_id: str | None = None,
        resume_title: str | None = None,
    ) -> dict[str, Any]:
        cfg = self._load_cfg()
        rid = (resume_id or "").strip() or None
        rtitle = (resume_title or "").strip() or None

        if rid and not rtitle:
            for item in self._read_resumes_cache():
                if item.get("id") == rid:
                    rtitle = item.get("title") or None
                    break

        cfg.apply.resume_id = rid
        cfg.apply.resume_title = rtitle
        save_config(cfg, self.config_path)
        return {
            "ok": True,
            "selected_id": cfg.apply.resume_id,
            "selected_title": cfg.apply.resume_title,
        }

    def apply_to_vacancy(
        self,
        *,
        vacancy_id: str,
        cover_letter: str | None = None,
        resume_id: str | None = None,
        resume_title: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        vid = str(vacancy_id)
        cfg = self._load_cfg()

        with ApplicationStorage(self.db_path) as storage:
            if not dry_run and storage.is_processed(vid):
                return {
                    "vacancy_id": vid,
                    "status": "skipped_already_processed",
                    "message": "Вакансия уже обработана ранее (есть в SQLite).",
                }
            applied_today = storage.count_applied_today()
            if not dry_run and applied_today >= cfg.apply.max_per_day:
                return {
                    "vacancy_id": vid,
                    "status": "limit_reached",
                    "message": f"Достигнут дневной лимит откликов ({applied_today}/{cfg.apply.max_per_day}).",
                }

        with HHPublicClient() as hh:
            detail = hh.get_vacancy_detail(vid)

        title = detail.get("name") or "Без названия"
        company = (detail.get("employer") or {}).get("name") or "—"
        url = detail.get("alternate_url") or f"https://hh.ru/vacancy/{vid}"
        salary_str = format_salary(detail.get("salary"))

        if detail.get("archived"):
            if not dry_run:
                with ApplicationStorage(self.db_path) as storage:
                    storage.record(
                        vacancy_id=vid,
                        title=title,
                        company=company,
                        url=url,
                        salary=salary_str,
                        query="mcp",
                        status="filtered:archived",
                    )
            return {
                "vacancy_id": vid,
                "title": title,
                "company": company,
                "url": url,
                "status": "filtered:archived",
                "message": "Вакансия в архиве.",
            }

        if cfg.filters.skip_with_test and detail.get("has_test"):
            if not dry_run:
                with ApplicationStorage(self.db_path) as storage:
                    storage.record(
                        vacancy_id=vid,
                        title=title,
                        company=company,
                        url=url,
                        salary=salary_str,
                        query="mcp",
                        status="filtered:has_test",
                    )
            return {
                "vacancy_id": vid,
                "title": title,
                "company": company,
                "url": url,
                "status": "filtered:has_test",
                "message": "В вакансии требуется пройти тест работодателя.",
            }

        letter = (cover_letter or "").strip()
        resume_text = load_resume_text(self.resume_path)
        generator = self._make_generator(cfg)
        if not letter:
            if generator is not None:
                try:
                    letter = generator.generate(detail, resume_text)
                except Exception:  # noqa: BLE001
                    letter = ""
            if not letter:
                letter = cfg.apply.fallback_cover_letter.format(title=title, company=company).strip()

        def _question_handler(question: str, options: list[str], kind: str) -> dict[str, Any]:
            if generator is not None:
                return generator.answer_question(
                    question=question,
                    options=options,
                    kind=kind,
                    resume_text=resume_text,
                    vacancy_title=title,
                )
            return answer_question_heuristic(question, options, kind, resume_text)

        target_resume_id = resume_id if resume_id is not None else cfg.apply.resume_id
        target_resume_title = resume_title if resume_title is not None else cfg.apply.resume_title

        if dry_run:
            return {
                "vacancy_id": vid,
                "title": title,
                "company": company,
                "url": url,
                "salary": salary_str,
                "resume_id": target_resume_id,
                "resume_title": target_resume_title,
                "cover_letter": letter,
                "status": "dry_run",
                "message": "Подготовлено (dry_run=True, отклик не отправлялся).",
            }

        intervention_reasons: list[str] = []

        def _nonblocking_wait(reason: str) -> bool:
            intervention_reasons.append(reason)
            return False

        with BrowserApplier(profile_dir=self.profile_dir, wait_callback=_nonblocking_wait) as applier:
            result = applier.apply(
                vacancy_url=url,
                cover_letter=letter,
                resume_title=target_resume_title,
                resume_id=target_resume_id,
                confirm_relocation=cfg.apply.confirm_relocation,
                answer_questions=cfg.apply.answer_questions,
                question_handler=_question_handler,
            )

        status = result.status
        message = result.message
        if status == "skipped_user" and intervention_reasons:
            status = "needs_user_action"
            message = f"Требуется действие пользователя в браузере: {intervention_reasons[-1]}"

        with ApplicationStorage(self.db_path) as storage:
            storage.record(
                vacancy_id=vid,
                title=title,
                company=company,
                url=url,
                salary=salary_str,
                query="mcp",
                status="skipped_user" if status == "needs_user_action" else status,
                cover_letter=letter if status == "applied" else None,
                error_message=message if status == "error" else None,
            )

        return {
            "vacancy_id": vid,
            "title": title,
            "company": company,
            "url": url,
            "status": status,
            "message": message,
            "cover_letter": letter,
        }

    def get_stats(self, *, status: str | None = None, limit: int = 20) -> dict[str, Any]:
        cfg = self._load_cfg()
        with ApplicationStorage(self.db_path) as storage:
            stats = storage.get_stats()
            recent = storage.get_recent(limit=limit, status=status or None)
        stats["max_per_day"] = cfg.apply.max_per_day
        return {"stats": stats, "recent": recent}

    def get_config(self) -> dict[str, Any]:
        cfg = self._load_cfg()
        return {
            "search": cfg.search.model_dump(),
            "filters": cfg.filters.model_dump(),
            "apply": cfg.apply.model_dump(),
            "llm": cfg.llm.model_dump(),
            "llm_base_url": cfg.llm_base_url,
            "llm_model": cfg.llm_model,
            "llm_api_key_set": bool(cfg.llm_api_key),
        }

    def update_config(
        self,
        *,
        queries: list[str] | None = None,
        include_any_words: list[str] | None = None,
        exclude_words: list[str] | None = None,
        schedule: str | None = None,
        experience: str | None = None,
        area: int | None = None,
        min_salary_rub: int | None = None,
        max_per_day: int | None = None,
        max_per_run: int | None = None,
    ) -> dict[str, Any]:
        cfg = self._load_cfg()
        if queries is not None:
            cfg.search.queries = [q.strip() for q in queries if q.strip()]
        if include_any_words is not None:
            cfg.filters.include_any_words = [w.strip() for w in include_any_words if w.strip()]
        if exclude_words is not None:
            cfg.filters.exclude_words = [w.strip() for w in exclude_words if w.strip()]
        if schedule is not None:
            cfg.search.schedule = schedule or None
        if experience is not None:
            cfg.search.experience = experience or None
        if area is not None:
            cfg.search.area = area if area > 0 else None
        if min_salary_rub is not None:
            cfg.filters.min_salary_rub = min_salary_rub if min_salary_rub > 0 else None
        if max_per_day is not None:
            cfg.apply.max_per_day = max_per_day
        if max_per_run is not None:
            cfg.apply.max_per_run = max_per_run

        save_config(cfg, self.config_path)
        return self.get_config()

    def get_resume_text(self) -> str:
        if not self.resume_path.exists():
            return ""
        return self.resume_path.read_text(encoding="utf-8")

    def update_resume_text(self, content: str) -> dict[str, Any]:
        save_resume_text(content, self.resume_path)
        return {"ok": True, "length": len(content)}

    def sync_applied_with_hh(self, max_pages: int = 10) -> dict[str, Any]:
        """Fetch real applied vacancy IDs from hh.ru negotiations and reconcile SQLite."""
        with BrowserApplier(profile_dir=self.profile_dir) as applier:
            real_ids = applier.fetch_applied_vacancy_ids(max_pages=max_pages)
        with ApplicationStorage(self.db_path) as storage:
            reconciled = storage.reconcile_applied(real_ids)
            stats = storage.get_stats()
        return {
            "real_on_hh": len(real_ids),
            "reconciled_to_error": reconciled,
            "stats": stats,
        }
