from abc import ABC, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ModelStrategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def build_estimator(self, random_state: int) -> BaseEstimator:
        pass

    def train_and_predict(
        self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, random_state: int
    ) -> np.ndarray:
        model = self.build_estimator(random_state)
        model.fit(X_train, y_train)
        return model.predict(X_test)


class LogisticRegressionStrategy(ModelStrategy):
    @property
    def name(self) -> str:
        return "LogisticRegression"

    def build_estimator(self, random_state: int) -> BaseEstimator:
        return LogisticRegression(max_iter=200, random_state=random_state)


class RandomForestStrategy(ModelStrategy):
    @property
    def name(self) -> str:
        return "RandomForestClassifier"

    def build_estimator(self, random_state: int) -> BaseEstimator:
        return RandomForestClassifier(n_estimators=50, random_state=random_state)


def get_model_strategy(model_key: str) -> ModelStrategy:
    strategies: dict[str, ModelStrategy] = {
        "logreg": LogisticRegressionStrategy(),
        "rf": RandomForestStrategy(),
    }
    if model_key not in strategies:
        raise ValueError(f"Неизвестная модель '{model_key}'. Доступны: {list(strategies.keys())}")
    return strategies[model_key]