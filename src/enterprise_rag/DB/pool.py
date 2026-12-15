from psycopg_pool import AsyncConnectionPool
from psycopg.rows import dict_row
from enterprise_rag.config.envconfig import get_env_setting


def create_connection_pool() -> AsyncConnectionPool:
    envSettings = get_env_setting()

    return AsyncConnectionPool(
        conninfo=envSettings.DATABASE_URL_POOLED,
        open=False,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row, "prepare_threshold": None},
    )
