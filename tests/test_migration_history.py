"""Restore safety and serialized startup against temporary SQLite files."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import create_engine, insert, select

import database as db
from scripts import check_migrations


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "restore.db"
    url = f"sqlite:///{path}"
    engine = create_engine(url)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(db, "DATABASE_URL", url)
    yield path
    engine.dispose()


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM schema_migrations WHERE version = 3",
        "DELETE FROM schema_migrations WHERE version = 1",
        "INSERT INTO schema_migrations(version) VALUES (5)",
        "INSERT INTO schema_migrations(version) VALUES (0)",
        "DELETE FROM schema_migrations",
        "DROP TABLE schema_migrations",
        "DROP TABLE revoked_badges",
        "ALTER TABLE sessions DROP COLUMN badge_info_json",
        "ALTER TABLE schema_migrations DROP COLUMN applied_at",
    ],
)
def test_invalid_restore_refused_without_writes(store, damage, capsys):
    db.init_db()
    with db.engine.begin() as conn:
        conn.execute(
            insert(db.DBAPIKey).values(
                api_key=db._api_key_lookup_digests("sample")[1], tier="test"
            )
        )
        conn.exec_driver_sql(damage)
    before = store.read_bytes()
    assert not db.check_schema_current()
    with pytest.raises(db.InvalidMigrationHistory):
        db.init_db()
    for mode in ("--check", "--apply"):
        assert check_migrations.main([mode]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["current"] is False
        assert report["database_healthy"] is True
    assert store.read_bytes() == before


@pytest.mark.parametrize("head", [1, 2, 3, 4])
def test_concurrent_startup_applies_each_pending_version_once(store, head):
    db.Base.metadata.create_all(db.engine)
    sample = "sample"
    digest = hashlib.sha256(sample.encode()).hexdigest()
    with db.engine.begin() as conn:
        for version in range(1, head + 1):
            conn.execute(insert(db.DBSchemaMigration).values(version=version))
        if head == 1:
            conn.exec_driver_sql("ALTER TABLE sessions DROP COLUMN badge_info_json")
            conn.exec_driver_sql("ALTER TABLE sessions DROP COLUMN access_token_hash")
        conn.execute(
            insert(db.DBAPIKey).values(
                api_key=sample if head < 3 else digest, tier="test"
            )
        )
    assert db.get_schema_version() == head
    ready = Barrier(2)

    def start():
        ready.wait(timeout=10)
        db.init_db()

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(start) for _ in range(2)]
        for worker in workers:
            worker.result()
    assert check_migrations.build_report(apply=True)["current"]
    assert db.check_schema_current()
    with db.engine.connect() as conn:
        assert conn.scalars(select(db.DBAPIKey.api_key)).one() == digest


def test_postgres_restore_and_concurrent_startup(monkeypatch):
    """Run only inside run_dual_store_trial's disposable socket directory."""
    import os
    from uuid import uuid4

    root = os.environ.get("METTLE_TEST_SOCKET_DIR")
    if not root:
        pytest.skip("requires isolated PostgreSQL socket")
    schema = "restore_" + uuid4().hex
    sample = "synthetic"
    engine = create_engine(
        "postgresql+psycopg2:///postgres",
        connect_args={"host": root, "options": f"-csearch_path={schema}"},
    )
    monkeypatch.setattr(db, "engine", engine)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            db.Base.metadata.create_all(conn)
            for version in (1, 2):
                conn.execute(insert(db.DBSchemaMigration).values(version=version))
            conn.execute(insert(db.DBAPIKey).values(api_key=sample, tier="test"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            workers = [pool.submit(db.init_db) for _ in range(2)]
            for worker in workers:
                worker.result()
        assert db.check_schema_current()
        with engine.begin() as conn:
            assert (
                conn.scalars(select(db.DBAPIKey.api_key)).one()
                == hashlib.sha256(sample.encode()).hexdigest()
            )
            conn.exec_driver_sql("DELETE FROM schema_migrations WHERE version = 3")
        assert not db.check_schema_current()
        with pytest.raises(db.InvalidMigrationHistory):
            db.init_db()
        with engine.connect() as conn:
            assert (
                conn.scalars(select(db.DBAPIKey.api_key)).one()
                == hashlib.sha256(b"synthetic").hexdigest()
            )
    finally:
        engine.dispose()
