"""End-to-end orchestrator for MPLADS data pipeline, unsupervised training, and supervised training."""

from src.data_pipeline import build_pipeline
from src.train_supervised import train_supervised
from src.train_unsupervised import train_unsupervised


def main() -> None:
    print("=== STEP 1: DATA PIPELINE ===")
    build_pipeline()
    print("\n=== STEP 2: UNSUPERVISED ANOMALY DETECTION ===")
    train_unsupervised()
    print("\n=== STEP 3: SUPERVISED PREDICTION MODELS ===")
    train_supervised()
    print("\nAll pipelines and models completed successfully!")


if __name__ == "__main__":
    main()
