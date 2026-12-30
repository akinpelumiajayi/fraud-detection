
import json
import logging

import numpy as np
from kafka import KafkaConsumer
from kafka.errors import KafkaError

from src.config import FEATURE_COLUMNS
from src.predict import FraudPredictor
from database.db import save_prediction, engine


BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC_NAME = "transactions"
CONSUMER_GROUP = "fraud-detection-group"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def validate_message(message):
    """Validate the transaction message structure and features."""

    if not isinstance(message, dict):
        raise ValueError("Kafka message must be a JSON object.")

    transaction_id = message.get("transaction_id")
    features = message.get("features")

    if not isinstance(transaction_id, str) or not transaction_id:
        raise ValueError("Missing or invalid transaction_id.")

    if not isinstance(features, dict):
        raise ValueError("Missing or invalid features object.")

    missing = [
        column for column in FEATURE_COLUMNS
        if column not in features
    ]

    extra = [
        column for column in features
        if column not in FEATURE_COLUMNS
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    try:
        values = np.array(
            [float(features[column]) for column in FEATURE_COLUMNS],
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Features must all be numeric.") from error

    if not np.isfinite(values).all():
        raise ValueError("Features cannot contain NaN or infinity.")

    return transaction_id, features


def main():
    logger.info("Loading fraud prediction model...")

    predictor = FraudPredictor()

    logger.info("Connecting to Kafka...")

    consumer = KafkaConsumer(
        TOPIC_NAME,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        group_id=CONSUMER_GROUP,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda value: json.loads(
            value.decode("utf-8")
        ),
        consumer_timeout_ms=10000,
    )

    logger.info("Listening for transactions...")

    processed_count = 0
    inserted_count = 0
    duplicate_count = 0

    try:
        for kafka_message in consumer:
            try:
                transaction_id, features = validate_message(
                    kafka_message.value
                )

                # Step 1: Run fraud prediction.
                prediction = predictor.predict_transaction(features)

                result = {
                    "transaction_id": transaction_id,
                    "kafka_topic": kafka_message.topic,
                    "kafka_partition": kafka_message.partition,
                    "kafka_offset": kafka_message.offset,
                    **prediction,
                }

                # Step 2: Save prediction to PostgreSQL.
                inserted = save_prediction(
                    transaction_id,
                    prediction,
                )

                if inserted:
                    inserted_count += 1
                    logger.info(
                        "DATABASE INSERTED | transaction_id=%s",
                        transaction_id,
                    )
                else:
                    duplicate_count += 1
                    logger.info(
                        "DATABASE DUPLICATE SKIPPED | transaction_id=%s",
                        transaction_id,
                    )

                # Step 3: Log the prediction.
                if result["prediction"] == 1:
                    logger.warning(
                        "FRAUD DETECTED | %s",
                        json.dumps(result),
                    )
                else:
                    logger.info(
                        "LEGITIMATE | %s",
                        json.dumps(result),
                    )

                # Step 4: Commit Kafka offset only after database success.
                consumer.commit()

                processed_count += 1

            except (ValueError, TypeError, KeyError) as error:
                logger.error(
                    "Invalid transaction message at offset %s: %s",
                    kafka_message.offset,
                    error,
                )

                # Demonstration behavior: discard invalid messages.
                # Production systems should use a dead-letter topic.
                consumer.commit()

    except KeyboardInterrupt:
        logger.info("Consumer interrupted by user.")

    except KafkaError:
        logger.exception("Kafka consumer error.")
        raise

    finally:
        consumer.close()
        engine.dispose()

        logger.info(
            "Consumer stopped. Processed=%s | Inserted=%s | Duplicates=%s",
            processed_count,
            inserted_count,
            duplicate_count,
        )


if __name__ == "__main__":
    main()
