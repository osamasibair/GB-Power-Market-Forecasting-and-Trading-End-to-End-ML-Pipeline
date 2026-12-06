"""Read and write pipeline tables in postgresql.

Writes only go to a local database (the Docker one, or localhost) unless ALLOW_REMOTE_DB_WRITES=1 is set, so research
runs can't overwrite the production tables by accident when DATABASE_URL is left pointing at them. Reading works
anywhere. The daily live job, which has to write to production, sets the switch in its workflow.
"""
import os

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

database_url = os.environ.get("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/electricity")
engine = create_engine(database_url, pool_pre_ping=True)
local_hosts = {None, "", "localhost", "127.0.0.1", "::1", "db"}


def check_writable(url=None):
    """Raise unless the database is local or remote writes are switched on."""
    host = make_url(url or database_url).host
    allow = os.environ.get("ALLOW_REMOTE_DB_WRITES") == "1"
    if host not in local_hosts and not allow:
        raise PermissionError(f"refusing to write to the database at {host}: only local databases can be written to. "
                              "Unset DATABASE_URL to use the local one, or set ALLOW_REMOTE_DB_WRITES=1 to write there on purpose.")


def save_table(df, name):
    check_writable()
    df.to_sql(name, engine, if_exists="replace", index_label="timestamp", chunksize=10_000)


def load_table(name):
    return pd.read_sql_table(name, engine, index_col="timestamp")
