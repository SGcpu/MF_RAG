from contextlib import contextmanager
from typing import Iterator

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

_pool: ConnectionPool | None = None


def _configure_connection(conn: Connection) -> None:
    """Register pgvector type adapters on each pooled connection."""
    register_vector(conn)


def get_pool() -> ConnectionPool:
    """Lazily initialize and return the Psycopg 3 connection pool."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=1,
            max_size=10,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row},
            open=True,
        )
    return _pool


def close_pool() -> None:
    """Close the global connection pool cleanly on shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_db_conn() -> Iterator[Connection]:
    """Yield a pooled Psycopg 3 connection with pgvector registered."""
    pool = get_pool()
    with pool.connection() as conn:
        yield conn


def check_db_health() -> dict[str, str]:
    """Verify PostgreSQL connectivity and installed pgvector extension version."""
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
            row = cur.fetchone()
            ext_version = row["extversion"] if row else "missing"
    return {"status": "ok", "pgvector_version": ext_version}
