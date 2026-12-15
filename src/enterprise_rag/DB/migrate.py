from enterprise_rag.DB.pool import create_connection_pool
from pathlib import Path


async def apply_migration():
    pool = create_connection_pool()

    await pool.open(wait=True)

    try:
        async with pool.connection() as conn:
            async with conn.transaction():
                # Prevent concurrent migration executions
                await conn.execute("SELECT pg_advisory_xact_lock(%s)", (82461592,))

                # Create migration tracking table
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version TEXT PRIMARY KEY,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)

                version = "001_initial_schema"

                # Check whether migration already exists
                cursor = await conn.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM schema_migrations
                        WHERE version = %s
                    ) AS applied
                    """,
                    (version,),
                )

                result = await cursor.fetchone()

                if result["applied"]:
                    print(f"Migration {version} already applied.")
                    return

                # Read SQL migration file
                migration_path = (
                    Path(__file__).parent / "migrations" / "001_migration_schema.sql"
                )

                sql = migration_path.read_text(encoding="utf-8")

                # Execute all SQL statements
                await conn.execute(sql, prepare=False)

                # Record successful migration
                await conn.execute(
                    """
                    INSERT INTO schema_migrations (version)
                    VALUES (%s)
                    """,
                    (version,),
                )

                print(f"Migration {version} applied successfully.")

    finally:
        await pool.close()


if __name__ == "__main__":
    import asyncio
    import sys

    if sys.platform == "win32":
        asyncio.run(apply_migration(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(apply_migration())
