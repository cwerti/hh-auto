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


def test_storage_reconcile_applied(tmp_path):
    db_file = tmp_path / "reconcile.db"
    with ApplicationStorage(db_file) as storage:
        for vid in ("101", "102", "103"):
            storage.record(
                vacancy_id=vid,
                title=f"Vac {vid}",
                company="Corp",
                url=f"https://hh.ru/vacancy/{vid}",
                salary="не указана",
                query="python",
                status="applied",
                cover_letter="Hi",
            )
        reconciled = storage.reconcile_applied({"101"})
        assert reconciled == 2
        stats = storage.get_stats()
        assert stats["applied"] == 1
        assert stats["error"] == 2
        assert storage.is_processed("101") is True
        assert storage.is_processed("102") is False
