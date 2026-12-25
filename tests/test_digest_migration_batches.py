"""Exercise migration ordering and transaction ownership with synthetic rows."""

import hashlib
from typing import cast

import pytest
from sqlalchemy import Table, create_engine, event, select

import database as db


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.mark.parametrize("count", [0, 1, 128])
@pytest.mark.parametrize("interrupt", [False, True])
def test_digest_batches(count, interrupt):
    table = cast(Table, db.DBAPIKey.__table__)
    engine = create_engine("sqlite:///:memory:")
    values = (["sample", digest("sample")] + [str(i) for i in range(count)])[:count]
    with engine.begin() as conn:
        table.create(conn)
        if values:
            conn.execute(
                table.insert(), [{"tier": "test", "api_key": v} for v in values]
            )

    batches = []

    @event.listens_for(engine, "before_cursor_execute")
    def observe(conn, cursor, statement, parameters, context, executemany):
        if context.isupdate:
            batches.append(len(parameters) if executemany else 1)
            if interrupt and len(batches) == 2:
                raise RuntimeError("interrupted phase two")

    def migrate():
        with engine.begin() as conn:
            db._upgrade_api_key_digests(conn)

    if interrupt and count:
        with pytest.raises(RuntimeError, match="interrupted phase two"):
            migrate()
    else:
        migrate()
    with engine.connect() as conn:
        actual = conn.scalars(select(table.c.api_key).order_by(table.c.id)).all()
    engine.dispose()
    assert actual == (values if interrupt else list(map(digest, values)))
    assert batches == ([count, count] if count else [])
