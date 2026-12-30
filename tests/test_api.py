
from fastapi.testclient import TestClient

from src.api.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


def test_root():
    with TestClient(app) as client:
        response = client.get("/")

        assert response.status_code == 200
        assert response.json()["project"] == "IndoAI ANPR"


def test_invalid_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "test.txt",
                    b"not an image",
                    "text/plain",
                )
            },
        )

        assert response.status_code == 415


def test_empty_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "empty.jpg",
                    b"",
                    "image/jpeg",
                )
            },
        )

        assert response.status_code == 400
