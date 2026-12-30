
import json
import uuid
from datetime import datetime, timezone

import numpy as np
from kafka import KafkaProducer
from kafka.errors import KafkaError

from src.config import FEATURE_COLUMNS, PROCESSED_DATA_PATH


BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC_NAME = "transactions"
NUMBER_OF_FRAUD_SAMPLES = 5
NUMBER_OF_LEGITIMATE_SAMPLES = 5


def load_demo_transactions():
    """Load a small, labelled mix for demonstration.

    The labels are used only to select a balanced demo sample.
    They are NEVER included in the Kafka messages.
    """
    features_path = PROCESSED_DATA_PATH / "X_test_raw.npy"
    labels_path = PROCESSED_DATA_PATH / "y_test.npy"

    if not features_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            "Test arrays not found. Run the preprocessing pipeline first."
        )

    X_test = np.load(features_path)
    y_test = np.load(labels_path)

    if len(X_test) != len(y_test):
        raise ValueError("Feature and label row counts do not match.")

    fraud_indices = np.flatnonzero(y_test == 1)
    legitimate_indices = np.flatnonzero(y_test == 0)

    if len(fraud_indices) < NUMBER_OF_FRAUD_SAMPLES:
        raise ValueError("Not enough fraud samples for the demo.")

    if len(legitimate_indices) < NUMBER_OF_LEGITIMATE_SAMPLES:
        raise ValueError("Not enough legitimate samples for the demo.")

    selected_indices = np.concatenate(
        [
            legitimate_indices[:NUMBER_OF_LEGITIMATE_SAMPLES],
            fraud_indices[:NUMBER_OF_FRAUD_SAMPLES],
        ]
    )

    # Interleave legitimate and fraud samples for easier demonstration.
    selected_indices = selected_indices.reshape(2, -1).T.flatten()

    transactions = []
    run_id = uuid.uuid4().hex[:8]

    for sequence, row_index in enumerate(selected_indices, start=1):
        row = X_test[row_index]

        transaction = {
            "transaction_id": f"demo-{run_id}-{sequence:03d}",
            "event_timestamp": datetime.now(timezone.utc).isoformat(),
            "features": {
                column: float(value)
                for column, value in zip(FEATURE_COLUMNS, row)
            },
        }

        transactions.append(transaction)

    return transactions


def main():
    transactions = load_demo_transactions()

    print(f"Connecting to Kafka at {BOOTSTRAP_SERVERS}...")

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        key_serializer=lambda key: key.encode("utf-8"),
        acks="all",
        retries=5,
    )

    try:
        for transaction in transactions:
            future = producer.send(
                TOPIC_NAME,
                key=transaction["transaction_id"],
                value=transaction,
            )

            metadata = future.get(timeout=30)

            print(
                f"Sent {transaction['transaction_id']} "
                f"to topic={metadata.topic}, "
                f"partition={metadata.partition}, "
                f"offset={metadata.offset}"
            )

        producer.flush()
        print(f"\nSuccessfully sent {len(transactions)} transactions.")

    except KafkaError:
        print("Kafka failed to publish one or more transactions.")
        raise

    finally:
        producer.close()


if __name__ == "__main__":
    main()
