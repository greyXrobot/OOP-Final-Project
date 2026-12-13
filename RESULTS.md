## Пример результата запуска команд №1 и №2

**1. Запуск эксперимента (по умолчанию `LogisticRegression`):**
```bash
uv run --with scikit-learn --with numpy python main.py
```

**2. Запуск с другой моделью (`RandomForest`) и параметрами:**
```bash
uv run --with scikit-learn --with numpy python main.py --model rf --seed 123 --output artifacts/rf_report.json

Вывод в консоль и содержимое файла `artifacts/report.json`:
```json
{
  "status": "SUCCESS",
  "config": {
    "dataset_name": "iris",
    "model_name": "logreg",
    "test_size": 0.2,
    "random_state": 42,
    "output_path": "artifacts/report.json"
  },
  "selected_model": "LogisticRegression",
  "metric_name": "accuracy",
  "metric_value": 0.9333
}
```

## Пример результата запуска команды №3
**3. Запуск тестов:**
```bash
uv run --with scikit-learn --with numpy --with pytest python -m pytest -v
```

================================================= test session starts =================================================

platform win32 -- Python 3.14.3, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\...\uv\cache\builds-v0\.tmpgCDymX\Scripts\python.exe

cachedir: .pytest_cache

rootdir: C:\...\ml_pipeline

collected 5 items

tests/test_pipeline.py::test_validation_passes_on_valid_data PASSED                                              [ 20%]

tests/test_pipeline.py::test_validation_fails_on_nan PASSED                                                      [ 40%]

tests/test_pipeline.py::test_validation_fails_on_single_class PASSED                                             [ 60%]

tests/test_pipeline.py::test_pipeline_end_to_end_and_reproducibility PASSED                                      [ 80%]

tests/test_pipeline.py::test_pipeline_prevents_data_leakage PASSED                                               [100%]

================================================== 5 passed in 2.99s ==================================================
