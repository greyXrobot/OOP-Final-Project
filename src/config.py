from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "iris"
    model_name: str = "logreg"  # Доступно: "logreg", "rf"
    test_size: float = 0.2
    random_state: int = 42
    output_path: str = "artifacts/report.json"

    def to_dict(self) -> dict:
        return asdict(self)
