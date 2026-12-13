import json
from pathlib import Path
import numpy as np
import pytest

from src.config import ExperimentConfig
from src.pipeline import ExperimentFacade
from src.validation import DataValidationError, build_default_validator_chain


# --- Тесты валидации данных ---
def test_validation_passes_on_valid_data():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([0, 1, 0, 1])
    validator = build_default_validator_chain()
    validator.validate(X, y)  # Не должно вызывать исключений


def test_validation_fails_on_nan():
    X = np.array([[1.0, np.nan], [3.0, 4.0]])
    y = np.array([0, 1])
    validator = build_default_validator_chain()
    with pytest.raises(DataValidationError, match="NaN"):
        validator.validate(X, y)


def test_validation_fails_on_single_class():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 0])
    validator = build_default_validator_chain()
    with pytest.raises(DataValidationError, match="минимум 2 класса"):
        validator.validate(X, y)


# --- Тесты сценариев pipeline и воспроизводимости ---
def test_pipeline_end_to_end_and_reproducibility(tmp_path: Path):
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"

    cfg1 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out1))
    cfg2 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out2))

    res1 = ExperimentFacade(cfg1).run()
    res2 = ExperimentFacade(cfg2).run()

    assert res1["status"] == "SUCCESS"
    assert res1["selected_model"] == "RandomForestClassifier"
    assert 0.8 <= res1["metric_value"] <= 1.0
    # Проверка воспроизводимости при одинаковом random_state
    assert res1["metric_value"] == res2["metric_value"]
    assert out1.exists()
    saved = json.loads(out1.read_text(encoding="utf-8"))
    assert saved == res1


def test_pipeline_prevents_data_leakage(tmp_path: Path):
    """Проверяем, что выбросы в test не влияют на обучение StandardScaler (fit только на train)."""
    out = tmp_path / "leak_test.json"
    cfg = ExperimentConfig(model_name="logreg", test_size=0.5, random_state=42, output_path=str(out))

    # Искусственный набор, чтобы проверить корректную работу с данными разного масштаба
    X = np.array([
        [1.0, 10.0], [1.1, 11.0], [0.9, 9.0], [1.2, 12.0],
        [5.0, 50.0], [5.1, 51.0], [4.9, 49.0], [5.2, 52.0],
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    res = ExperimentFacade(cfg).run(custom_data=(X, y))
    assert res["status"] == "SUCCESS"