
# backend/create_admin.py

import getpass
import sys

from sqlalchemy.exc import IntegrityError

from backend.auth import hash_password
from backend.config import settings
from backend.database import SessionLocal
from backend.models import User


def create_production_admin():
    if settings.ENVIRONMENT.strip().lower() != "production":
        print("ERROR: This command is allowed only in production.")
        sys.exit(1)

    db = SessionLocal()

    try:
        existing_admin = db.query(User).filter(
            User.role == "admin"
        ).first()

        if existing_admin:
            print("ERROR: An administrator account already exists.")
            print("No account was created.")
            return

        username = input("Admin username: ").strip()
        full_name = input("Admin full name: ").strip()
        department = input("Admin department: ").strip()

        if not username or not full_name or not department:
            print("ERROR: All fields are required.")
            return

        if len(username) > 64 or len(full_name) > 120 or len(department) > 64:
            print("ERROR: One or more fields exceed the allowed length.")
            return

        existing_user = db.query(User).filter(
            User.username == username
        ).first()

        if existing_user:
            print("ERROR: This username is already registered.")
            return

        password = getpass.getpass("Admin password: ")
        confirm_password = getpass.getpass("Confirm password: ")

        if password != confirm_password:
            print("ERROR: Passwords do not match.")
            return

        if len(password) < 12:
            print("ERROR: Password must contain at least 12 characters.")
            return

        admin = User(
            username=username,
            full_name=full_name,
            hashed_password=hash_password(password),
            role="admin",
            department=department,
            monthly_claim_limit=200000.0,
            is_active=True,
        )

        db.add(admin)
        db.commit()

        print(f"SUCCESS: Production administrator '{username}' created.")

    except IntegrityError:
        db.rollback()
        print("ERROR: Account creation failed because of a database conflict.")

    except Exception:
        db.rollback()
        print("ERROR: Administrator creation failed. Check server configuration.")

    finally:
        db.close()


if __name__ == "__main__":
    create_production_admin()
