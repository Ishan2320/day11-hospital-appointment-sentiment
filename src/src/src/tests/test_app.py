import pytest
from src.config import ConfigError, load_settings
from src.model import ValidationError, predict_sentiment, sanitize_text, train_model


@pytest.mark.parametrize("model_type", ["svm", "decision_tree"])
def test_classification_and_timings(model_type: str):
    pipeline, train_ms = train_model(model_type=model_type)
    assert train_ms >= 0

    pos = predict_sentiment(pipeline, "Great experience booking my morning appointment", model_type=model_type)
    neg = predict_sentiment(pipeline, "Appointment canceled without notice and long wait", model_type=model_type)

    assert pos.label in {"positive", "neutral", "negative"}
    assert neg.label in {"positive", "neutral", "negative"}
    assert pos.timing_ms >= 0
    assert neg.timing_ms >= 0


def test_edge_cases_and_unsafe_inputs():
    with pytest.raises(ValidationError):
        sanitize_text("")
    with pytest.raises(ValidationError):
        sanitize_text("   \n\t  ")
    with pytest.raises(ValidationError):
        sanitize_text(None)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        sanitize_text("a" * 101, max_length=100)


def test_unicode_input():
    pipeline, _ = train_model(model_type="svm")
    res = predict_sentiment(pipeline, "Need slot for Dr. José — urgent follow-up! 🩺", model_type="svm")
    assert res.label in {"positive", "neutral", "negative"}


def test_invalid_env_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAX_TEXT_LENGTH", "-5")
    with pytest.raises(ConfigError):
        load_settings()
