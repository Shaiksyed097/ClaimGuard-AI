
# tests/conftest.py

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.database as database
import backend.main as main

from backend.config import BASE_DIR
from backend.models import Base


# Dedicated SQLite database for pytest
TEST_DATABASE_PATH = BASE_DIR / "claimguard_test.db"
TEST_DATABASE_URL = f"sqlite:///{TEST_DATABASE_PATH.as_posix()}"

test_engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    future=True,
)

TestSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=test_engine,
)


# Redirect application startup to the test database
database.engine = test_engine
database.SessionLocal = TestSessionLocal

main.engine = test_engine
main.SessionLocal = TestSessionLocal


# Override FastAPI database dependency
def override_get_db():
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


main.app.dependency_overrides[database.get_db] = override_get_db
