from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.browser_applier import BrowserApplier
from src.config import AppConfig, load_config, load_resume_text
from src.hh_client import HHPublicClient, format_salary, matches_filters
from src.llm import CoverLetterGenerator, answer_question_heuristic
from src.storage import ApplicationStorage


def _make_cover_letter(
    *,
    cfg: AppConfig,
    vacancy_detail: dict,
    resume_text: str,
    generator: CoverLetterGenerator | None,
    console: Console,
) -> str:
    title = vacancy_detail.get("name") or "вакансия"
    company = (vacancy_detail.get("employer") or {}).get("name") or "ваша компания"

    if cfg.apply.use_llm_cover_letter and generator is not None:
        try:
            text = generator.generate(vacancy_detail, resume_text)
            if text:
                return text
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]LLM недоступен ({exc}), использую шаблон письма.[/yellow]")

    return cfg.apply.fallback_cover_letter.format(title=title, company=company).strip()


def _cmd_login(console: Console) -> int:
    with BrowserApplier(console=console) as applier:
        applier.login()
    console.print("[green]Профиль браузера сохранён в data/browser_profile.[/green]")
    return 0


def _cmd_stats(console: Console) -> int:
    with ApplicationStorage() as storage:
        stats = storage.get_stats()
        recent = storage.get_recent(limit=15)

    summary = (
        f"Всего записей: [bold]{stats.get('total', 0)}[/bold] | "
        f"Отправлено сегодня: [bold green]{stats.get('applied_today', 0)}[/bold green] | "
        f"Успешных всего: [green]{stats.get('applied', 0)}[/green] | "
        f"Уже были отклики: {stats.get('skipped_already_applied', 0)} | "
        f"С тестом/внешние: {stats.get('skipped_test', 0) + stats.get('skipped_external', 0)} | "
        f"Ошибки: [red]{stats.get('error', 0)}[/red]"
    )
    console.print(Panel(summary, title="Статистика откликов hh.ru"))

    if not recent:
        console.print("[dim]История откликов пока пуста.[/dim]")
        return 0

    table = Table(title="Последние записи (до 15)")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Вакансия", style="bold")
    table.add_column("Компания")
    table.add_column("Статус")
    table.add_column("Запрос", style="dim")
    table.add_column("Обновлено", style="dim")

    for row in recent:
        table.add_row(
            str(row["vacancy_id"]),
            str(row["title"])[:45],
            str(row["company"])[:28],
            str(row["status"]),
            str(row["query"] or ""),
            str(row["updated_at"])[:19].replace("T", " "),
        )
    console.print(table)
    return 0


def _cmd_run(args: argparse.Namespace, console: Console) -> int:
    cfg = load_config(args.config)
    resume_text = load_resume_text("resume.txt")
    max_per_run = args.limit if args.limit is not None else cfg.apply.max_per_run

    generator: CoverLetterGenerator | None = None
    if cfg.apply.use_llm_cover_letter and cfg.llm_api_key:
        generator = CoverLetterGenerator(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            model=cfg.llm_model,
            llm_cfg=cfg.llm,
        )
    elif cfg.apply.use_llm_cover_letter and not cfg.llm_api_key:
        console.print(
            "[yellow]LLM_API_KEY не задан в .env — для писем будет использоваться запасной шаблон.[/yellow]"
        )

    console.print(
        f"[cyan]Поиск вакансий на hh.ru[/cyan] по запросам: {', '.join(cfg.search.queries)} "
        f"(за {cfg.search.period_days} дн., schedule={cfg.search.schedule or 'любой'})"
    )

    with HHPublicClient() as hh:
        raw_vacancies = hh.search_all(cfg.search)
        console.print(f"Найдено уникальных вакансий: [bold]{len(raw_vacancies)}[/bold]")

        filtered: list[dict] = []
        rejected_reasons: dict[str, int] = {}

        with ApplicationStorage() as storage:
            applied_today = storage.count_applied_today()
            for vac in raw_vacancies:
                vid = str(vac.get("id") or "")
                if not args.dry_run and storage.is_processed(vid):
                    rejected_reasons["already_in_db"] = rejected_reasons.get("already_in_db", 0) + 1
                    continue
                ok, reason = matches_filters(vac, cfg.filters)
                if not ok:
                    rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                    continue
                filtered.append(vac)

        if rejected_reasons:
            reasons_str = ", ".join(f"{k}: {v}" for k, v in sorted(rejected_reasons.items()))
            console.print(f"[dim]Отфильтровано: {reasons_str}[/dim]")

        candidates = filtered[:max_per_run]
        console.print(
            f"Подходит под фильтры: [bold green]{len(filtered)}[/bold green]. "
            f"В текущем запуске к обработке (limit={max_per_run}): [bold]{len(candidates)}[/bold]."
        )

        if not candidates:
            console.print("[yellow]Подходящих новых вакансий не найдено.[/yellow]")
            return 0

        table = Table(title="Найденные подходящие вакансии")
        table.add_column("#", justify="right", style="dim")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Вакансия", style="bold")
        table.add_column("Компания")
        table.add_column("Зарплата")
        table.add_column("Запрос", style="dim")

        for idx, vac in enumerate(candidates, start=1):
            employer = (vac.get("employer") or {}).get("name") or "—"
            table.add_row(
                str(idx),
                str(vac.get("id")),
                str(vac.get("name") or "")[:48],
                employer[:28],
                format_salary(vac.get("salary")),
                str(vac.get("_matched_query") or ""),
            )
        console.print(table)

        if args.dry_run:
            if args.preview_letters > 0:
                preview_count = min(args.preview_letters, len(candidates))
                console.print(f"\n[cyan]Предпросмотр сопроводительных писем ({preview_count} шт.):[/cyan]")
                for vac in candidates[:preview_count]:
                    vid = str(vac["id"])
                    detail = hh.get_vacancy_detail(vid)
                    letter = _make_cover_letter(
                        cfg=cfg,
                        vacancy_detail=detail,
                        resume_text=resume_text,
                        generator=generator,
                        console=console,
                    )
                    title = detail.get("name") or vac.get("name") or vid
                    employer = (detail.get("employer") or {}).get("name") or "—"
                    console.print(Panel(letter, title=f"{title} — {employer} ({vid})"))
            console.print("[green]Dry-run завершён. Отклики не отправлялись.[/green]")
            return 0

        if applied_today >= cfg.apply.max_per_day:
            console.print(
                f"[yellow]Достигнут дневной лимит откликов ({applied_today}/{cfg.apply.max_per_day}).[/yellow]"
            )
            return 0

        remaining_today = cfg.apply.max_per_day - applied_today
        to_apply = candidates[:remaining_today]

        with ApplicationStorage() as storage, BrowserApplier(console=console) as applier:
            success_count = 0
            for idx, vac in enumerate(to_apply, start=1):
                vid = str(vac["id"])
                url = vac.get("alternate_url") or f"https://hh.ru/vacancy/{vid}"
                title = vac.get("name") or "Без названия"
                company = (vac.get("employer") or {}).get("name") or "—"
                salary_str = format_salary(vac.get("salary"))
                query = str(vac.get("_matched_query") or "")

                console.print(f"\n[bold][{idx}/{len(to_apply)}][/bold] {title} — {company} ({url})")
                detail = hh.get_vacancy_detail(vid)
                ok_full, reason_full = matches_filters(detail, cfg.filters)
                if not ok_full:
                    console.print(f"[dim]Пропуск по полному описанию: {reason_full}[/dim]")
                    storage.record(
                        vacancy_id=vid,
                        title=title,
                        company=company,
                        url=url,
                        salary=salary_str,
                        query=query,
                        status=f"filtered:{reason_full}",
                    )
                    continue

                letter = _make_cover_letter(
                    cfg=cfg,
                    vacancy_detail=detail,
                    resume_text=resume_text,
                    generator=generator,
                    console=console,
                )

                def _q_handler(question: str, options: list[str], kind: str):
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
                    success_count += 1
                    console.print(f"[green]✓ {result.message}[/green]")
                elif result.status == "error":
                    console.print(f"[red]✗ Ошибка: {result.message}[/red]")
                else:
                    console.print(f"[yellow]• {result.status}: {result.message}[/yellow]")

                if idx < len(to_apply):
                    delay = random.uniform(cfg.apply.delay_min_sec, max(cfg.apply.delay_min_sec, cfg.apply.delay_max_sec))
                    console.print(f"[dim]Пауза {delay:.1f} сек...[/dim]")
                    time.sleep(delay)

        console.print(f"\n[bold green]Готово. Отправлено откликов в этом запуске: {success_count}[/bold green]")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hh-auto-apply",
        description="Поиск вакансий hh.ru (python/backend/ai), генерация писем через LLM и отклик через браузер.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("login", help="Открыть браузер для ручного входа в hh.ru и сохранения сессии.")

    run_p = sub.add_parser("run", help="Найти вакансии и (без --dry-run) отправить отклики.")
    run_p.add_argument("--dry-run", action="store_true", help="Только поиск и фильтрация без отправки откликов.")
    run_p.add_argument(
        "--preview-letters",
        type=int,
        default=0,
        help="В режиме --dry-run показать сгенерированные письма для первых N вакансий.",
    )
    run_p.add_argument("--limit", type=int, default=None, help="Максимум вакансий к обработке за запуск.")
    run_p.add_argument("--config", default="config.yaml", help="Путь к YAML-файлу конфигурации.")

    sub.add_parser("stats", help="Показать статистику и последние отклики из SQLite.")

    web_p = sub.add_parser("web", help="Запустить локальный веб-интерфейс управления.")
    web_p.add_argument("--host", default="127.0.0.1", help="Хост сервера (по умолчанию 127.0.0.1).")
    web_p.add_argument("--port", type=int, default=8080, help="Порт сервера (по умолчанию 8080).")
    web_p.add_argument("--open", action="store_true", help="Автоматически открыть браузер после запуска.")

    sub.add_parser("mcp", help="Запустить MCP-сервер (stdio) для AI-агента.")

    sync_p = sub.add_parser("sync-applied", help="Сверить локальную БД с реальными откликами на hh.ru.")
    sync_p.add_argument("--pages", type=int, default=10, help="Сколько страниц откликов проверить на hh.ru.")
    return parser


def _cmd_web(args: argparse.Namespace, console: Console) -> int:
    import threading
    import webbrowser
    import uvicorn
    from src.web_app import create_app

    url = f"http://{args.host}:{args.port}"
    console.print(f"[bold cyan]Запуск веб-интерфейса:[/bold cyan] {url}")
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    console = Console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "login":
        return _cmd_login(console)
    if args.command == "stats":
        return _cmd_stats(console)
    if args.command == "run":
        return _cmd_run(args, console)
    if args.command == "web":
        return _cmd_web(args, console)
    if args.command == "mcp":
        from src.mcp_server import create_mcp_server

        create_mcp_server().run(transport="stdio")
        return 0
    if args.command == "sync-applied":
        from src.service import HHService

        res = HHService().sync_applied_with_hh(max_pages=args.pages)
        console.print(
            f"[green]Сверка завершена.[/green] Реальных откликов на hh.ru: {res['real_on_hh']} | "
            f"Исправлено ложных записей в БД: {res['reconciled_to_error']} | "
            f"Статистика: {res['stats']}"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
