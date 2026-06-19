import asyncio
import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import aio_pika
import aio_pika.abc
from minio import Minio

from model import FoodDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

INPUT_QUEUE  = "food_detection.requests"
RESULT_QUEUE = "food_detection.results"
FAILED_QUEUE = "food_detection.failed"

PREFETCH_COUNT = 1

detector = FoodDetector("models/best.pt")
log.info("Model ready.")

minio_client = Minio(
    os.environ.get("MINIO_ENDPOINT", "localhost:9000"),
    access_key=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
    secret_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin123"),
    secure=False,
)

_executor = ThreadPoolExecutor(max_workers=1)


def _run_detection(image_key: str, bucket: str) -> dict:
    tmp_path = None
    try:
        response = minio_client.get_object(bucket, image_key)
        image_bytes = response.read()
        response.close()
        response.release_conn()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        detections = detector.detect(tmp_path)
        if not detections:
            raise ValueError("No food detected in image")

        return detector.solution(detections, total_grams=600)

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


async def on_message(
    message: aio_pika.abc.AbstractIncomingMessage,
    channel: aio_pika.abc.AbstractChannel,
) -> None:
    body = json.loads(message.body)
    detection_id = body.get("detection_id", "unknown")
    log.info("Received detection job %s", detection_id)

    try:
        loop = asyncio.get_running_loop()
        ml_response = await loop.run_in_executor(
            _executor,
            _run_detection,
            body["image_key"],
            body["bucket"],
        )

        await channel.default_exchange.publish(
            aio_pika.Message(
                body=json.dumps({
                    "detection_id": detection_id,
                    "ml_response": ml_response,
                }).encode(),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            ),
            routing_key=RESULT_QUEUE,
        )
        log.info("Detection %s completed — %d item(s) found", detection_id, len(ml_response.get("items", [])))

    except Exception as exc:
        log.error("Detection %s failed: %s", detection_id, exc, exc_info=True)
        await channel.default_exchange.publish(
            aio_pika.Message(
                body=json.dumps({
                    "detection_id": detection_id,
                    "error_msg": str(exc),
                }).encode(),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            ),
            routing_key=FAILED_QUEUE,
        )

    finally:
        await message.ack()


async def main() -> None:
    while True:
        try:
            connection = await aio_pika.connect_robust(
                host=os.environ.get("RABBITMQ_HOST", "localhost"),
                port=int(os.environ.get("RABBITMQ_PORT", 5672)),
                login=os.environ.get("RABBITMQ_DEFAULT_USER", "guest"),
                password=os.environ.get("RABBITMQ_DEFAULT_PASS", "guest"),
                heartbeat=60,
            )
            async with connection:
                channel = await connection.channel()
                await channel.set_qos(prefetch_count=PREFETCH_COUNT)

                await asyncio.gather(
                    channel.declare_queue(INPUT_QUEUE,  durable=True),
                    channel.declare_queue(RESULT_QUEUE, durable=True),
                    channel.declare_queue(FAILED_QUEUE, durable=True),
                )

                queue = await channel.get_queue(INPUT_QUEUE)
                log.info("Waiting for jobs on %s …", INPUT_QUEUE)

                async with queue.iterator() as queue_iter:
                    async for message in queue_iter:
                        asyncio.create_task(on_message(message, channel))

       
        except Exception as exc:
            log.warning("RabbitMQ connection lost (%s), retrying in 5s…", exc)
            await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())
