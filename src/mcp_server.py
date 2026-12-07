from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.service import HHService


def create_mcp_server(base_dir: Path | None = None) -> MCPServer:
    """Create and configure the MCPServer exposing hh-auto-apply tools."""
    mcp = MCPServer("hh-auto-apply")
    service = HHService(base_dir=base_dir)

    @mcp.tool()
    def hh_search_vacancies(
        queries: list[str] | None = None,
        schedule: str | None = None,
        experience: str | None = None,
        area: int | None = None,
        period_days: int | None = None,
        limit: int = 20,
        include_processed: bool = False,
    ) -> dict[str, Any]:
        """Search and filter hh.ru vacancies. Uses config.yaml defaults for omitted args."""
        return service.search_vacancies(
            queries=queries,
            schedule=schedule,
            experience=experience,
            area=area,
            period_days=period_days,
            limit=limit,
            include_processed=include_processed,
        )

    @mcp.tool()
    def hh_get_vacancy(vacancy_id: str) -> dict[str, Any]:
        """Get full vacancy details (description, key_skills, salary, company, flags) from hh.ru."""
        return service.get_vacancy_details(vacancy_id)

    @mcp.tool()
    def hh_generate_cover_letter(vacancy_id: str) -> dict[str, Any]:
        """Generate a tailored cover letter for a hh.ru vacancy using resume.txt and LLM."""
        return service.generate_cover_letter(vacancy_id)

    @mcp.tool()
    def hh_apply_vacancy(
        vacancy_id: str,
        cover_letter: str | None = None,
        resume_id: str | None = None,
        resume_title: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Apply to a hh.ru vacancy via the saved browser profile (supports dry_run=True)."""
        return service.apply_to_vacancy(
            vacancy_id=vacancy_id,
            cover_letter=cover_letter,
            resume_id=resume_id,
            resume_title=resume_title,
            dry_run=dry_run,
        )

    @mcp.tool()
    def hh_list_resumes(sync: bool = False) -> dict[str, Any]:
        """List candidate resumes from hh.ru cache, or sync live from hh.ru when sync=True."""
        return service.list_hh_resumes(sync=sync)

    @mcp.tool()
    def hh_select_resume(
        resume_id: str | None = None,
        resume_title: str | None = None,
    ) -> dict[str, Any]:
        """Select which hh.ru resume (by id or title) is used for future applications."""
        return service.select_hh_resume(resume_id=resume_id, resume_title=resume_title)

    @mcp.tool()
    def hh_get_stats(status: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Get application statistics and recent records from SQLite history."""
        return service.get_stats(status=status, limit=limit)

    @mcp.tool()
    def hh_get_config() -> dict[str, Any]:
        """Read current search, filter, apply, and LLM settings (API key masked)."""
        return service.get_config()

    @mcp.tool()
    def hh_update_config(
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
        """Partially update search, filter, or apply limits in config.yaml."""
        return service.update_config(
            queries=queries,
            include_any_words=include_any_words,
            exclude_words=exclude_words,
            schedule=schedule,
            experience=experience,
            area=area,
            min_salary_rub=min_salary_rub,
            max_per_day=max_per_day,
            max_per_run=max_per_run,
        )

    @mcp.tool()
    def hh_get_resume_text() -> str:
        """Read candidate resume text from resume.txt."""
        return service.get_resume_text()

    @mcp.tool()
    def hh_update_resume_text(content: str) -> dict[str, Any]:
        """Update candidate resume text in resume.txt."""
        return service.update_resume_text(content)

    return mcp


if __name__ == "__main__":
    create_mcp_server().run(transport="stdio")
