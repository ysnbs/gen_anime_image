import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the startup that loads the generator
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert isinstance(r.json()["model_loaded"], bool)


def test_index_returns_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Anime Character Studio" in r.text


def test_generate_png_is_reproducible(client):
    a = client.get("/generate", params={"seed": 1})
    b = client.get("/generate", params={"seed": 1})
    assert a.status_code == 200
    assert a.headers["content-type"] == "image/png"
    assert a.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert a.content == b.content


def test_generate_rejects_negative_seed(client):
    assert client.get("/generate", params={"seed": -1}).status_code == 422


def test_mix(client):
    r = client.get("/mix", params={"seed_a": 1, "seed_b": 2, "alpha": 0.3})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"


@pytest.mark.parametrize("alpha", [-0.1, 1.5])
def test_mix_alpha_out_of_range(client, alpha):
    r = client.get("/mix", params={"seed_a": 1, "seed_b": 2, "alpha": alpha})
    assert r.status_code == 422
