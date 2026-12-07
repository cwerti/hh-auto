from __future__ import annotations

import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.browser_applier import BrowserApplier
from src.config import load_config, load_resume_text
from src.hh_client import HHPublicClient, format_salary
from src.llm import CoverLetterGenerator, answer_question_heuristic
from src.storage import ApplicationStorage


class JobManager:
    """Thread-safe coordinator for background login and apply jobs in the web UI."""

    def __init__(self, profile_dir: str | Path = "data/browser_profile") -> None:
        self.profile_dir = Path(profile_dir)
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._intervention_event = threading.Event()
        self._intervention_result = True

        self._mode: str = "idle"
        self._status: str = "idle"
        self._waiting_reason: str = ""
        self._progress: dict[str, int] = {"current": 0, "total": 0, "applied": 0}
        self._logs: list[dict[str, Any]] = []
        self._next_log_id: int = 1
        self._candidates: dict[str, dict[str, Any]] = {}
        self._worker: threading.Thread | None = None

    def _log(self, message: str, level: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(
                {
                    "id": self._next_log_id,
                    "ts": ts,
                    "level": level,
                    "message": message,
                }
            )
            self._next_log_id += 1
            if len(self._logs) > 500:
                self._logs = self._logs[-500:]

    def set_candidates(self, candidates: list[dict[str, Any]]) -> None:
        with self._lock:
            self._candidates = {str(v["id"]): v for v in candidates if v.get("id")}

    def get_candidate(self, vacancy_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._candidates.get(str(vacancy_id))

    def _is_busy_locked(self) -> bool:
        return self._status in ("running", "waiting_user")

    def is_busy(self) -> bool:
        with self._lock:
            return self._is_busy_locked()

    def _wait_for_user(self, reason: str) -> bool:
        with self._lock:
            if self._stop_requested.is_set():
                return False
            self._status = "waiting_user"
            self._waiting_reason = reason
            self._intervention_event.clear()
            self._intervention_result = False

        self._log(f"Требуется действие пользователя: {reason}", level="warning")
        self._intervention_event.wait()

        with self._lock:
            result = self._intervention_result and not self._stop_requested.is_set()
            if self._status == "waiting_user":
                self._status = "running"
            self._waiting_reason = ""
        return result

    def resolve_intervention(self, proceed: bool) -> bool:
        with self._lock:
            if self._status != "waiting_user":
                return False
            self._intervention_result = proceed
            self._intervention_event.set()
        self._log(
            "Пользователь продолжил работу." if proceed else "Пользователь выбрал пропуск.",
            level="info",
        )
        return True

    def request_stop(self) -> bool:
        with self._lock:
            if not self._is_busy_locked():
                return False
            self._stop_requested.set()
            self._intervention_result = False
            self._intervention_event.set()
        self._log("Запрошена остановка задачи...", level="warning")
        return True

    def snapshot(self, since_log_id: int = 0) -> dict[str, Any]:
        with self._lock:
            new_logs = [entry for entry in self._logs if entry["id"] > since_log_id]
            return {
                "mode": self._mode,
                "status": self._status,
                "waiting_reason": self._waiting_reason,
                "progress": dict(self._progress),
                "logs": new_logs,
                "last_log_id": self._next_log_id - 1,
            }

    def start_login(self) -> None:
        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("Уже выполняется другая задача.")
            self._stop_requested.clear()
            self._mode = "login"
            self._status = "running"
            self._waiting_reason = ""
            self._progress = {"current": 0, "total": 1, "applied": 0}

        self._log("Открываю браузер Chromium для входа на hh.ru...", level="info")

        def _worker() -> None:
            try:
                with BrowserApplier(
                    profile_dir=self.profile_dir,
                    wait_callback=self._wait_for_user,
                ) as applier:
                    applier.login()
                with self._lock:
                    self._status = "done"
                    self._progress["current"] = 1
                self._log("Сессия hh.ru сохранена в data/browser_profile.", level="success")
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._status = "error"
                self._log(f"Ошибка при входе: {exc}", level="error")

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()

    def start_apply(
        self,
        *,
        vacancy_ids: list[str],
        custom_letters: dict[str, str],
        config_path: Path,
        env_path: Path,
        resume_path: Path,
        db_path: Path,
    ) -> None:
        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("Уже выполняется другая задача.")
            selected = [dict(self._candidates[vid]) for vid in vacancy_ids if str(vid) in self._candidates]
            if not selected:
                raise ValueError("Не выбрано ни одной вакансии из текущего поиска.")
            self._stop_requested.clear()
            self._mode = "apply"
            self._status = "running"
            self._waiting_reason = ""
            self._progress = {"current": 0, "total": len(selected), "applied": 0}

        self._log(f"Запуск откликов: выбрано вакансий {len(selected)}.", level="info")

        def _worker() -> None:
            try:
                cfg = load_config(config_path, env_path)
                resume_text = load_resume_text(resume_path)

                generator: CoverLetterGenerator | None = None
                if cfg.apply.use_llm_cover_letter and cfg.llm_api_key:
                    generator = CoverLetterGenerator(
                        api_key=cfg.llm_api_key,
                        base_url=cfg.llm_base_url,
                        model=cfg.llm_model,
                        llm_cfg=cfg.llm,
                    )

                with ApplicationStorage(db_path) as storage:
                    applied_today = storage.count_applied_today()
                    if applied_today >= cfg.apply.max_per_day:
                        self._log(
                            f"Достигнут дневной лимит откликов ({applied_today}/{cfg.apply.max_per_day}).",
                            level="warning",
                        )
                        with self._lock:
                            self._status = "done"
                        return

                    remaining = cfg.apply.max_per_day - applied_today
                    queue = selected[:remaining]
                    if len(queue) < len(selected):
                        self._log(
                            f"Ограничено дневным лимитом: в работу взято {len(queue)} из {len(selected)}.",
                            level="warning",
                        )
                        with self._lock:
                            self._progress["total"] = len(queue)

                    with HHPublicClient() as hh, BrowserApplier(
                        profile_dir=self.profile_dir,
                        wait_callback=self._wait_for_user,
                    ) as applier:
                        for idx, vac in enumerate(queue, start=1):
                            if self._stop_requested.is_set():
                                self._log("Отклики остановлены пользователем.", level="warning")
                                break

                            vid = str(vac["id"])
                            title = vac.get("name") or "Без названия"
                            company = (vac.get("employer") or {}).get("name") or "—"
                            url = vac.get("alternate_url") or f"https://hh.ru/vacancy/{vid}"
                            salary_str = format_salary(vac.get("salary"))
                            query = str(vac.get("_matched_query") or "")

                            with self._lock:
                                self._progress["current"] = idx

                            self._log(f"[{idx}/{len(queue)}] {title} — {company}", level="info")

                            detail = hh.get_vacancy_detail(vid)
                            if detail.get("archived"):
                                self._log("Пропуск: вакансия в архиве", level="warning")
                                storage.record(
                                    vacancy_id=vid,
                                    title=title,
                                    company=company,
                                    url=url,
                                    salary=salary_str,
                                    query=query,
                                    status="filtered:archived",
                                )
                                continue
                            if cfg.filters.skip_with_test and detail.get("has_test"):
                                self._log("Пропуск: в вакансии есть обязательный тест", level="warning")
                                storage.record(
                                    vacancy_id=vid,
                                    title=title,
                                    company=company,
                                    url=url,
                                    salary=salary_str,
                                    query=query,
                                    status="filtered:has_test",
                                )
                                continue

                            letter = (custom_letters.get(vid) or "").strip()
                            if not letter:
                                if cfg.apply.use_llm_cover_letter and generator is not None:
                                    try:
                                        letter = generator.generate(detail, resume_text)
                                    except Exception as exc:  # noqa: BLE001
                                        self._log(
                                            f"LLM недоступен ({exc}), использую шаблон письма.",
                                            level="warning",
                                        )
                                if not letter:
                                    letter = cfg.apply.fallback_cover_letter.format(
                                        title=title,
                                        company=company,
                                    ).strip()

                            def _q_handler(question: str, options: list[str], kind: str) -> dict[str, Any]:
                                if generator is not None:
                                    return generator.answer_question(
                                        question=question,
                                        options=options,
                                        kind=kind,
                                        resume_text=resume_text,
                                        vacancy_title=title,
                                    )
                                return answer_question_heuristic(question, options, kind, resume_text)

                            result = applier.apply(
                                vacancy_url=url,
                                cover_letter=letter,
                                resume_title=cfg.apply.resume_title,
                                resume_id=cfg.apply.resume_id,
                                confirm_relocation=cfg.apply.confirm_relocation,
                                answer_questions=cfg.apply.answer_questions,
                                question_handler=_q_handler,
                            )
                            storage.record(
                                vacancy_id=vid,
                                title=title,
                                company=company,
                                url=url,
                                salary=salary_str,
                                query=query,
                                status=result.status,
                                cover_letter=letter if result.status == "applied" else None,
                                error_message=result.message if result.status == "error" else None,
                            )

                            if result.status == "applied":
                                with self._lock:
                                    self._progress["applied"] += 1
                                self._log(f"✓ {result.message}", level="success")
                            elif result.status == "error":
                                self._log(f"✗ Ошибка: {result.message}", level="error")
                            else:
                                self._log(f"• {result.status}: {result.message}", level="warning")

                            if idx < len(queue) and not self._stop_requested.is_set():
                                delay = random.uniform(
                                    cfg.apply.delay_min_sec,
                                    max(cfg.apply.delay_min_sec, cfg.apply.delay_max_sec),
                                )
                                self._log(f"Пауза {delay:.1f} сек...", level="info")
                                if self._stop_requested.wait(timeout=delay):
                                    self._log("Отклики остановлены пользователем.", level="warning")
                                    break

                with self._lock:
                    self._status = "done"
                    applied_cnt = self._progress["applied"]
                self._log(f"Готово! Отправлено откликов: {applied_cnt}.", level="success")
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._status = "error"
                self._log(f"Критическая ошибка: {exc}", level="error")

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()
