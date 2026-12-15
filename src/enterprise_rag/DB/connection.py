from psycopg_pool import AsyncConnectionPool


async def test_connection(pool: AsyncConnectionPool):

    async with pool.connection() as conn:

        result = await conn.execute("SELECT current_database(), current_user, now()")

        return await result.fetchone()
