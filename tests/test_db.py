import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import db
from db import check_writable, engine, load_table, save_table

remote = "postgresql+psycopg://user:secret@ep-example-123.eu-west-2.aws.neon.tech/neondb?sslmode=require"


@pytest.mark.parametrize("url", ["postgresql+psycopg://postgres:postgres@localhost:5432/electricity",
                                 "postgresql+psycopg://postgres:postgres@127.0.0.1:5432/electricity",
                                 "postgresql+psycopg://postgres:postgres@db:5432/electricity",
                                 "postgresql+psycopg:///electricity"])
def test_local_databases_can_be_written_to(url, monkeypatch):
    monkeypatch.delenv("ALLOW_REMOTE_DB_WRITES", raising=False)
    check_writable(url)


def test_a_remote_database_is_refused_unless_switched_on(monkeypatch):
    monkeypatch.delenv("ALLOW_REMOTE_DB_WRITES", raising=False)
    with pytest.raises(PermissionError, match="ep-example-123"):
        check_writable(remote)
    monkeypatch.setenv("ALLOW_REMOTE_DB_WRITES", "0")
    with pytest.raises(PermissionError):
        check_writable(remote)
    monkeypatch.setenv("ALLOW_REMOTE_DB_WRITES", "1")
    check_writable(remote)


def test_save_table_writes_nothing_to_a_remote_database(monkeypatch):
    monkeypatch.delenv("ALLOW_REMOTE_DB_WRITES", raising=False)
    monkeypatch.setattr(db, "database_url", remote)
    written = []
    monkeypatch.setattr(pd.DataFrame, "to_sql", lambda self, *args, **kwargs: written.append(args))
    with pytest.raises(PermissionError):
        save_table(pd.DataFrame({"demand": [1.0]}), "anything")
    assert written == []


def test_error_message_does_not_show_the_password(monkeypatch):
    monkeypatch.delenv("ALLOW_REMOTE_DB_WRITES", raising=False)
    with pytest.raises(PermissionError) as error:
        check_writable(remote)
    assert "secret" not in str(error.value)


def test_reading_a_remote_database_is_not_blocked(monkeypatch):
    monkeypatch.delenv("ALLOW_REMOTE_DB_WRITES", raising=False)
    monkeypatch.setattr(db, "database_url", remote)
    read = []
    monkeypatch.setattr(pd, "read_sql_table", lambda name, *args, **kwargs: read.append(name) or pd.DataFrame())
    load_table("features")
    assert read == ["features"]


def test_save_and_load_give_back_the_same_table():
    index = pd.date_range("2026-01-01", periods=3, freq="30min", name="timestamp")
    df = pd.DataFrame({"demand": [21000.5, 21500.0, 22000.25], "period": [1, 2, 3]}, index=index)
    try:
        save_table(df, "test_roundtrip")
    except OperationalError:
        pytest.skip("database isn't running")
    try:
        pd.testing.assert_frame_equal(load_table("test_roundtrip"), df, check_freq=False)
    finally:
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE test_roundtrip"))