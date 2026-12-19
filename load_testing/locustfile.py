import random

from locust import HttpUser, task, between


SAMPLE_TEXTS = [
    "This product is absolutely amazing!",
    "I am disappointed with the service.",
    "Kubernetes makes deployment easier.",
    "The application is very slow.",
    "ScaleAI is working perfectly.",
    "I really enjoyed this experience.",
]


class ScaleAIUser(HttpUser):

    wait_time = between(1, 3)

    @task
    def predict(self):
        payload = {
            "text": random.choice(SAMPLE_TEXTS)
        }

        with self.client.post(
            "/predict",
            json=payload,
            catch_response=True,
            timeout=60,
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                data = response.json()

                if data.get("sentiment") not in (
                    "POSITIVE", "NEGATIVE"
                ):
                    response.failure("Invalid sentiment")

                elif not 0 <= data["confidence"] <= 1:
                    response.failure("Invalid confidence")

                elif data["inference_time_ms"] < 0:
                    response.failure("Invalid inference time")

                else:
                    response.success()

            except (ValueError, KeyError, TypeError):
                response.failure("Invalid response")