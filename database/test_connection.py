from sqlalchemy import inspect, text

from database.db import engine, init_db, check_connection


def main():
    print("Checking PostgreSQL connection...")
    check_connection()
    print("PostgreSQL connection successful.")

    print("\nCreating database tables...")
    init_db()
    print("Database tables initialized.")

    with engine.connect() as connection:
        version = connection.execute(
            text("SELECT version()")
        ).scalar_one()

    print("\nPostgreSQL server:")
    print(version)

    inspector = inspect(engine)
    tables = inspector.get_table_names()

    print("\nTables in the database:")
    for table in tables:
        print(f"- {table}")

    engine.dispose()


if __name__ == "__main__":
    main()