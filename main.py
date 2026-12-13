import argparse
import json
from src.config import ExperimentConfig
from src.pipeline import ExperimentFacade


def main() -> None:
    parser = argparse.ArgumentParser(description="Воспроизводимый ML-pipeline классификации")
    parser.add_argument("--model", type=str, default="logreg", choices=["logreg", "rf"])
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="artifacts/report.json")
    args = parser.parse_args()

    config = ExperimentConfig(
        model_name=args.model,
        test_size=args.test_size,
        random_state=args.seed,
        output_path=args.output,
    )

    facade = ExperimentFacade(config)
    result = facade.run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()