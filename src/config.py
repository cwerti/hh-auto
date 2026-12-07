from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class SearchConfig(BaseModel):
    queries: list[str] = Field(default_factory=lambda: ["python", "backend python", "ai python"])
    area: Optional[int] = None
    schedule: Optional[str] = "remote"
    experience: Optional[str] = None
    period_days: int = Field(default=7, ge=1, le=30)
    per_page: int = Field(default=50, ge=1, le=100)
    max_pages_per_query: int = Field(default=2, ge=1, le=20)
    search_field: Optional[str] = None


class FilterConfig(BaseModel):
    include_any_words: list[str] = Field(default_factory=list)
    exclude_words: list[str] = Field(default_factory=list)
    skip_with_test: bool = True
    min_salary_rub: Optional[int] = None


class ApplyConfig(BaseModel):
    resume_id: Optional[str] = None
    resume_title: Optional[str] = None
    max_per_run: int = Field(default=15, ge=1)
    max_per_day: int = Field(default=50, ge=1)
    delay_min_sec: float = Field(default=8.0, ge=0.0)
    delay_max_sec: float = Field(default=15.0, ge=0.0)
    confirm_relocation: bool = True
    answer_questions: bool = True
    use_llm_cover_letter: bool = True
    fallback_cover_letter: str = (
        "Здравствуйте! Заинтересовала вакансия «{title}» в {company}. "
        "Имею релевантный опыт в Python/Backend/AI разработке. Буду рад обсудить детали."
    )


class LLMConfig(BaseModel):
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)
    max_tokens: int = Field(default=450, ge=50)
    system_prompt: str = (
        "Ты помогаешь кандидату писать короткие и предметные сопроводительные письма на русском языке."
    )


class AppConfig(BaseModel):
    search: SearchConfig = Field(default_factory=SearchConfig)
    filters: FilterConfig = Field(default_factory=FilterConfig)
    apply: ApplyConfig = Field(default_factory=ApplyConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    # Runtime settings loaded from environment variables
    llm_api_key: Optional[str] = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"


def load_config(config_path: str | Path = "config.yaml", env_path: str | Path = ".env") -> AppConfig:
    """Load YAML configuration and merge LLM credentials from .env / environment."""
    env_file = Path(env_path)
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)

    cfg_file = Path(config_path)
    raw: dict = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw = loaded

    app_cfg = AppConfig.model_validate(raw)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if api_key and api_key != "your-api-key-here":
        app_cfg.llm_api_key = api_key
    app_cfg.llm_base_url = os.getenv("LLM_BASE_URL", app_cfg.llm_base_url).strip() or app_cfg.llm_base_url
    app_cfg.llm_model = os.getenv("LLM_MODEL", app_cfg.llm_model).strip() or app_cfg.llm_model
    return app_cfg


def load_resume_text(resume_path: str | Path = "resume.txt") -> str:
    """Read candidate resume text from disk."""
    path = Path(resume_path)
    if not path.exists():
        return ""
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    return "\n".join(lines).strip()


def save_config(cfg: AppConfig, config_path: str | Path = "config.yaml") -> None:
    """Save search, filters, apply, and llm sections to YAML without secrets."""
    payload = {
        "search": cfg.search.model_dump(),
        "filters": cfg.filters.model_dump(),
        "apply": cfg.apply.model_dump(),
        "llm": cfg.llm.model_dump(),
    }
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)


def save_env(
    api_key: str | None,
    base_url: str,
    model: str,
    env_path: str | Path = ".env",
) -> None:
    """Create or update LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL in .env."""
    path = Path(env_path)
    existing: dict[str, str] = {}
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    if api_key is not None and api_key.strip():
        existing["LLM_API_KEY"] = api_key.strip()
        os.environ["LLM_API_KEY"] = api_key.strip()
    existing["LLM_BASE_URL"] = base_url.strip() or "https://api.openai.com/v1"
    existing["LLM_MODEL"] = model.strip() or "gpt-4o-mini"
    os.environ["LLM_BASE_URL"] = existing["LLM_BASE_URL"]
    os.environ["LLM_MODEL"] = existing["LLM_MODEL"]

    lines = [f"{k}={v}" for k, v in existing.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_resume_text(text: str, resume_path: str | Path = "resume.txt") -> None:
    """Write resume text to disk in UTF-8."""
    path = Path(resume_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
