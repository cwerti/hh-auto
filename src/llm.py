from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from src.config import LLMConfig
from src.hh_client import format_salary, strip_html

_NEGATIVE_OPTION_MARKERS = (
    "нет опыта",
    "не использую",
    "не стоит пользоваться",
    "такой возможности или желания - нет",
    "такой возможности нет",
    "не готов",
    "отсутствует",
    "нет, ",
    "другими фреймворками в данный момент",
)

_POSITIVE_OPTION_MARKERS = (
    "регулярно",
    "могу любым",
    "да,",
    "да ",
    "использую",
    "могу",
    "нахожусь в рф",
    "готов",
)


def answer_question_heuristic(
    question: str,
    options: list[str],
    kind: str,
    resume_text: str,
) -> dict[str, Any]:
    """Select sensible employer-questionnaire answers using resume keywords and heuristics."""
    q_low = (question or "").lower()
    resume_low = (resume_text or "").lower()

    if kind == "text" or not options:
        if "зарплат" in q_low or "доход" in q_low or "ожидан" in q_low:
            return {"text": "Готов обсудить уровень компенсации на собеседовании в зависимости от задач и зоны ответственности."}
        if "город" in q_low or "локац" in q_low or "находитесь" in q_low or "переезд" in q_low:
            return {"text": "Нахожусь в РФ, рассматриваю удалённый или гибридный формат работы."}
        if "опыт" in q_low or "стек" in q_low or "проект" in q_low:
            return {
                "text": (
                    "Более 3 лет коммерческой разработки на Python (FastAPI, LLM/RAG, LiteLLM, Langfuse, "
                    "Redis Streams, Kafka, RabbitMQ, Celery, PostgreSQL, pytest, GitLab CI/CD)."
                )
            }
        return {
            "text": (
                "Имею 3+ года опыта в коммерческой разработке на Python/FastAPI и AI/LLM-сервисах, "
                "готов подробно ответить на вопросы на собеседовании."
            )
        }

    resume_tokens = {
        tok
        for tok in re.findall(r"[a-zа-яё0-9+#.-]{2,}", resume_low)
        if len(tok) >= 2
    }

    scored: list[tuple[int, int]] = []
    for idx, opt in enumerate(options):
        opt_low = (opt or "").strip().lower()
        if not opt_low or "свой вариант" in opt_low:
            continue

        score = 0
        if any(neg in opt_low for neg in _NEGATIVE_OPTION_MARKERS):
            score -= 50
        if opt_low in ("нет", "нет."):
            score -= 50
        if any(pos in opt_low for pos in _POSITIVE_OPTION_MARKERS):
            score += 12

        opt_tokens = {
            tok
            for tok in re.findall(r"[a-zа-яё0-9+#.-]{2,}", opt_low)
            if len(tok) >= 3
        }
        overlap = len(opt_tokens & resume_tokens)
        score += overlap * 6

        if "выписк" in opt_low or "госуслуг" in opt_low or "ип" in opt_low or "гпх" in opt_low:
            score += 4
        if "зарубеж" in opt_low and "переезж" in opt_low:
            score -= 20
        if "нет, нахожусь зарубеж" in opt_low:
            score -= 30

        scored.append((score, idx))

    if not scored:
        return {"selected_indices": [0]}

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    if kind == "checkbox":
        positives = [idx for sc, idx in scored if sc > 0]
        if positives:
            return {"selected_indices": positives[:2]}
    return {"selected_indices": [scored[0][1]]}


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

    def answer_question(
        self,
        question: str,
        options: list[str],
        kind: str,
        resume_text: str,
        vacancy_title: str = "",
    ) -> dict[str, Any]:
        """Use LLM to answer a single hh.ru employer question, falling back to heuristics."""
        try:
            if kind == "text" or not options:
                prompt = (
                    f"Вакансия: {vacancy_title or 'Python/Backend/AI'}\n"
                    f"Вопрос работодателя: {question}\n\n"
                    f"Резюме кандидата:\n{(resume_text or '')[:2500]}\n\n"
                    'Верни строго JSON вида {"text": "краткий предметный ответ от первого лица на русском (1-3 предложения)"}.'
                )
            else:
                opts_str = "\n".join(f"{i}: {opt}" for i, opt in enumerate(options))
                rule = (
                    "Выбери ровно ОДИН индекс наиболее подходящего варианта (избегай «Свой вариант»)."
                    if kind == "radio"
                    else "Выбери от 1 до 3 наиболее подходящих индексов (избегай «Свой вариант»)."
                )
                prompt = (
                    f"Вакансия: {vacancy_title or 'Python/Backend/AI'}\n"
                    f"Вопрос работодателя ({kind}): {question}\n"
                    f"Варианты:\n{opts_str}\n\n"
                    f"Резюме кандидата:\n{(resume_text or '')[:2500]}\n\n"
                    f"{rule} Верни строго JSON вида {{\"selected_indices\": [0]}}."
                )

            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0.2,
                max_tokens=200,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Ты помогаешь кандидату честно и выгодно отвечать на скрининговые вопросы работодателя на hh.ru "
                            "строго на основе резюме кандидата. Отвечай только валидным JSON без markdown."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            raw = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw, re.S)
            if match:
                parsed = json.loads(match.group(0))
                if kind == "text" or not options:
                    text = str(parsed.get("text") or "").strip()
                    if text:
                        return {"text": text}
                else:
                    idxs = [
                        int(i)
                        for i in (parsed.get("selected_indices") or [])
                        if isinstance(i, int) and 0 <= i < len(options)
                    ]
                    if idxs:
                        return {"selected_indices": idxs[:1] if kind == "radio" else idxs}
        except Exception:  # noqa: BLE001
            pass

        return answer_question_heuristic(question, options, kind, resume_text)
