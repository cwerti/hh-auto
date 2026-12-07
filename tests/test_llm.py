from types import SimpleNamespace

from src.config import LLMConfig
from src.llm import CoverLetterGenerator, answer_question_heuristic


class _FakeCompletions:
    def __init__(self) -> None:
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  Готовое письмо.  "))]
        )


class _FakeOpenAI:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_cover_letter_generator_builds_prompt_and_strips_response():
    fake_client = _FakeOpenAI()
    gen = CoverLetterGenerator(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        llm_cfg=LLMConfig(temperature=0.4, max_tokens=300, system_prompt="Системный промпт"),
        client=fake_client,  # type: ignore[arg-type]
    )

    vacancy = {
        "name": "Python AI Engineer",
        "employer": {"name": "NeuralTech"},
        "salary": {"from": 250000, "currency": "RUR"},
        "key_skills": [{"name": "Python"}, {"name": "FastAPI"}, {"name": "LLM"}],
        "description": "<p>Разработка AI-агентов и backend на FastAPI.</p>",
    }
    result = gen.generate(vacancy, "Опыт 3 года на Python и FastAPI.")

    assert result == "Готовое письмо."
    sent = fake_client.chat.completions.last_kwargs
    assert sent["model"] == "gpt-4o-mini"
    assert sent["messages"][0]["content"] == "Системный промпт"
    user_msg = sent["messages"][1]["content"]
    assert "Python AI Engineer" in user_msg
    assert "NeuralTech" in user_msg
    assert "Python, FastAPI, LLM" in user_msg
    assert "Опыт 3 года на Python и FastAPI." in user_msg


def test_answer_question_heuristic_prefers_resume_match_and_skips_negative():
    resume = "Опыт 3 года Python FastAPI Kafka RabbitMQ Redis Streams pytest, нахожусь в РФ."
    q1 = answer_question_heuristic(
        "Есть ли у вас опыт работы с RabbitMQ или другими брокерами сообщений?",
        [
            "Нет опыта",
            "Да, с RabbitMQ",
            "Да, и с RabbitMQ, и с другими брокерами (Kafka, Redis Streams)",
            "Свой вариант",
        ],
        "radio",
        resume,
    )
    assert q1["selected_indices"] == [2]

    q2 = answer_question_heuristic(
        "Скажите, вы сейчас находитесь в РФ?",
        [
            "Да, нахожусь в РФ и собираюсь оставаться здесь",
            "Нет, нахожусь зарубежом",
            "Свой вариант",
        ],
        "radio",
        resume,
    )
    assert q2["selected_indices"] == [0]

    q_text = answer_question_heuristic("Расскажите кратко о вашем опыте на Python", [], "text", resume)
    assert "Python" in q_text["text"]
