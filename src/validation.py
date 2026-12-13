from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class DataValidationError(ValueError):
    """Исключение при нарушении правил валидации данных."""


class DataValidator(ABC):
    def __init__(self) -> None:
        self._next_validator: Optional["DataValidator"] = None

    def set_next(self, validator: "DataValidator") -> "DataValidator":
        self._next_validator = validator
        return validator

    def validate(self, X: np.ndarray, y: np.ndarray) -> None:
        self._check(X, y)
        if self._next_validator:
            self._next_validator.validate(X, y)

    @abstractmethod
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        pass


class NotEmptyValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0 or y.size == 0 or len(X) != len(y):
            raise DataValidationError("Данные пусты или не совпадает размерность X и y.")


class NoNaNValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if np.isnan(X).any() or np.isnan(y).any():
            raise DataValidationError("Обнаружены пропущенные значения (NaN).")


class MinClassesValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            raise DataValidationError("Для классификации требуется минимум 2 класса.")


def build_default_validator_chain() -> DataValidator:
    not_empty = NotEmptyValidator()
    no_nan = NoNaNValidator()
    min_classes = MinClassesValidator()

    not_empty.set_next(no_nan).set_next(min_classes)
    return not_empty