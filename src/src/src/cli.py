import argparse
import json
import sys

from src.config import ConfigError, load_settings
from src.model import ValidationError, predict_sentiment, train_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify sentiment for hospital appointment booking text."
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Patient booking message or feedback to classify.",
    )
    parser.add_argument(
        "--model",
        choices=["svm", "decision_tree"],
        default=None,
        help="Override model type ('svm' or 'decision_tree').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        settings = load_settings()
        args = parse_args(argv)
        model_type = args.model or settings.model_type

        pipeline, train_ms = train_model(model_type=model_type)
        result = predict_sentiment(
            pipeline=pipeline,
            text=args.text,
            model_type=model_type,
            max_length=settings.max_text_length,
        )

        print(json.dumps({
            "sentiment": result.label,
            "model": result.model_type,
            "train_time_ms": round(train_ms, 3),
            "predict_time_ms": round(result.timing_ms, 3),
        }))
        return 0
    except (ConfigError, ValidationError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    except Exception:
        print(json.dumps({"error": "Unexpected internal error."}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
