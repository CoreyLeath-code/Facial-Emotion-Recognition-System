"""Regression tests for information disclosure in the legacy prediction API."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

APP_PATH = Path(__file__).resolve().parents[2] / "app" / "main.py"
PRIVATE_DETAIL = "private model path /srv/internal/model.h5"


@pytest.fixture
def legacy_api(monkeypatch):
    # The legacy Keras/OpenCV app is not part of the PyTorch package dependencies.
    # Stub those imports so tests exercise the actual HTTP handler without a model.
    keras = MagicMock()
    keras_models = MagicMock()
    keras.models = keras_models
    monkeypatch.setitem(sys.modules, "keras", keras)
    monkeypatch.setitem(sys.modules, "keras.models", keras_models)
    monkeypatch.setitem(sys.modules, "cv2", MagicMock())
    monkeypatch.setitem(sys.modules, "numpy", MagicMock())
    spec = importlib.util.spec_from_file_location("legacy_prediction_api", APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "preprocess_image", MagicMock(return_value="image"))
    module.np.max.return_value = 0.875
    module.np.argmax.return_value = 3
    return module


@pytest.mark.parametrize("failure_stage", ["preprocessing", "prediction"])
def test_internal_exception_is_not_exposed(legacy_api, failure_stage, caplog):
    if failure_stage == "preprocessing":
        legacy_api.preprocess_image.side_effect = ValueError(PRIVATE_DETAIL)
    else:
        legacy_api.model.predict.side_effect = RuntimeError(PRIVATE_DETAIL)

    with TestClient(legacy_api.app) as client:
        response = client.post("/predict", files={"file": ("face.png", b"image", "image/png")})

    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error", "status": "failure"}
    assert PRIVATE_DETAIL not in response.text
    assert PRIVATE_DETAIL not in caplog.text
    assert "Emotion prediction failed" in caplog.text


def test_success_response_is_unchanged(legacy_api):
    with TestClient(legacy_api.app) as client:
        response = client.post("/predict", files={"file": ("face.png", b"image", "image/png")})

    assert response.status_code == 200
    assert response.json() == {
        "predicted_emotion": "Happy",
        "confidence": 0.875,
        "status": "success",
    }
