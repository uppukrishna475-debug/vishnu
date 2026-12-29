from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


def test_home_page():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_predict_page():
    response = client.post(
        "/predict",
        data={
            "sepal_length": "5.1",
            "sepal_width": "3.5",
            "petal_length": "1.4",
            "petal_width": "0.2",
        },
    )

    assert response.status_code == 200
    assert "Iris Setosa" in response.text
    assert 'value="5.1"' in response.text
    assert 'value="3.5"' in response.text
    assert 'value="1.4"' in response.text
    assert 'value="0.2"' in response.text


def test_predict_requires_all_measurements():
    response = client.post(
        "/predict",
        data={
            "sepal_length": "5.1",
            "sepal_width": "3.5",
            "petal_length": "1.4",
        },
    )

    assert response.status_code == 422