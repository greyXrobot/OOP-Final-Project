import json
from pathlib import Path
from typing import Tuple
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ExperimentConfig
from src.models import get_model_strategy
from src.validation import DataValidator, build_default_validator_chain


class ExperimentFacade:
    """Фасад, инкапсулирующий полный цикл ML-эксперимента."""

    def __init__(
        self,
        config: ExperimentConfig,
        validator: DataValidator | None = None,
    ) -> None:
        self.config = config
        self.validator = validator or build_default_validator_chain()
        self.strategy = get_model_strategy(config.model_name)

    def _load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.config.dataset_name != "iris":
            raise ValueError(f"Датасет '{self.config.dataset_name}' не поддерживается.")
        data = load_iris()
        return data.data, data.target

    def run(self, custom_data: Tuple[np.ndarray, np.ndarray] | None = None) -> dict:
        try:
            # 1. Загрузка данных
            X, y = custom_data if custom_data is not None else self._load_data()

            # 2. Проверка данных (Chain of Responsibility)
            self.validator.validate(X, y)

            # 3. Воспроизводимое разделение train/test
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=y,
            )

            # 4. Предобработка строго на train-части (исключаем утечку данных)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # 5. Обучение и предсказание (Strategy)
            y_pred = self.strategy.train_and_predict(
                X_train_scaled, y_train, X_test_scaled, self.config.random_state
            )

            # 6. Оценка качества
            acc = float(accuracy_score(y_test, y_pred))

            report = {
                "status": "SUCCESS",
                "config": self.config.to_dict(),
                "selected_model": self.strategy.name,
                "metric_name": "accuracy",
                "metric_value": round(acc, 4),
            }
        except Exception as exc:
            report = {
                "status": f"FAILED: {exc}",
                "config": self.config.to_dict(),
                "selected_model": self.strategy.name,
                "metric_name": "accuracy",
                "metric_value": None,
            }
            self._save_report(report)
            raise

        # 7. Сохранение результата
        self._save_report(report)
        return report

    def _save_report(self, report: dict) -> None:
        out_file = Path(self.config.output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")