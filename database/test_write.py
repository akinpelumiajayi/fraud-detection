from sqlalchemy import select

from database.db import (
    PredictionEvent,
    SessionLocal,
    init_db,
    save_prediction,
)


def main():
    init_db()

    transaction_id = "database-test-001"

    test_prediction = {
        "model_name": "xgboost",
        "model_version": "1.0.0",
        "fraud_probability": 0.95,
        "decision_threshold": 0.48189353942871094,
        "prediction": 1,
        "prediction_label": "fraud",
    }

    print("Testing first database write...")

    first_insert = save_prediction(
        transaction_id,
        test_prediction,
    )

    print(f"First insert successful: {first_insert}")

    print("\nTesting duplicate protection...")

    second_insert = save_prediction(
        transaction_id,
        test_prediction,
    )

    print(f"Second insert successful: {second_insert}")

    with SessionLocal() as session:
        records = session.scalars(
            select(PredictionEvent).where(
                PredictionEvent.transaction_id == transaction_id
            )
        ).all()

        print(f"\nMatching database records: {len(records)}")

        for record in records:
            print(f"Transaction ID: {record.transaction_id}")
            print(f"Prediction: {record.prediction_label}")
            print(f"Fraud probability: {record.fraud_probability}")

        # Remove the temporary test record.
        for record in records:
            session.delete(record)

        session.commit()

    print("\nTemporary test record removed.")


if __name__ == "__main__":
    main()