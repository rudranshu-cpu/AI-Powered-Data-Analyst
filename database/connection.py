
import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()


def get_database_engine():

    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    database = os.getenv("DB_NAME")

    if not all([user, password, database]):
        raise ValueError(
            "Check DB_USER, DB_PASSWORD and DB_NAME in .env"
        )

    engine = create_engine(
        f"mysql+pymysql://{user}:{password}"
        f"@{host}:{port}/{database}",
        pool_pre_ping=True
    )

    return engine


def test_database_connection():

    engine = get_database_engine()

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT VERSION()")
        )

        return result.scalar()
