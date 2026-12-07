from src.storage import ApplicationStorage


def test_storage_deduplication_and_stats(tmp_path):
    db_file = tmp_path / "apps.db"
    with ApplicationStorage(db_file) as storage:
        assert storage.is_processed("101") is False

        storage.record(
            vacancy_id="101",
            title="Python Backend",
            company="Acme",
            url="https://hh.ru/vacancy/101",
            salary="200000 RUR",
            query="python",
            status="applied",
            cover_letter="Здравствуйте!",
        )
        assert storage.is_processed("101") is True
        assert storage.count_applied_today() == 1

        # Errors remain retryable (is_processed returns False)
        storage.record(
            vacancy_id="102",
            title="AI Engineer",
            company="Beta",
            url="https://hh.ru/vacancy/102",
            salary="не указана",
            query="ai",
            status="error",
            error_message="Timeout",
        )
        assert storage.is_processed("102") is False

        stats = storage.get_stats()
        assert stats["total"] == 2
        assert stats["applied"] == 1
        assert stats["error"] == 1
        assert stats["applied_today"] == 1
        assert len(storage.get_recent(10)) == 2
