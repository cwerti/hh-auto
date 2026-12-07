from __future__ import annotations

from typing import Any

from openai import OpenAI

from src.config import LLMConfig
from src.hh_client import format_salary, strip_html


class CoverLetterGenerator:
    """Generate tailored cover letters using any OpenAI-compatible LLM API."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        llm_cfg: LLMConfig,
        client: OpenAI | None = None,
    ) -> None:
        self.model = model
        self.llm_cfg = llm_cfg
        self._client = client or OpenAI(api_key=api_key, base_url=base_url)

    def build_user_prompt(self, vacancy_detail: dict[str, Any], resume_text: str) -> str:
        title = vacancy_detail.get("name") or "Без названия"
        employer = (vacancy_detail.get("employer") or {}).get("name") or "Компания не указана"
        salary = format_salary(vacancy_detail.get("salary"))
        skills_raw = vacancy_detail.get("key_skills") or []
        skills = ", ".join(s.get("name", "") for s in skills_raw if isinstance(s, dict)) or "не указаны"
        description = strip_html(vacancy_detail.get("description"))
        if not description:
            snippet = vacancy_detail.get("snippet") or {}
            description = " ".join(
                filter(
                    None,
                    [
                        strip_html(snippet.get("requirement")),
                        strip_html(snippet.get("responsibility")),
                    ],
                )
            )
        description = description[:3500]

        resume_block = resume_text.strip() or "Резюме не заполнено (опирайся только на общий профиль Python/Backend/AI)."

        return (
            f"Вакансия: {title}\n"
            f"Компания: {employer}\n"
            f"Зарплата: {salary}\n"
            f"Ключевые навыки: {skills}\n\n"
            f"Описание вакансии:\n{description}\n\n"
            f"Резюме кандидата:\n{resume_block}\n\n"
            "Напиши сопроводительное письмо от первого лица для отклика на эту вакансию."
        )

    def generate(self, vacancy_detail: dict[str, Any], resume_text: str) -> str:
        user_prompt = self.build_user_prompt(vacancy_detail, resume_text)
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.llm_cfg.temperature,
            max_tokens=self.llm_cfg.max_tokens,
            messages=[
                {"role": "system", "content": self.llm_cfg.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or ""
        return content.strip()
