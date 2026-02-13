from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Dict


class Settings(BaseSettings):
    # Root path to dataset (images + metadata CSV). Configure via env or .env file.
    DATASET_PATH: Path = Path("C:/Users/MONISH V/Downloads/archive (2)/Jewellery_Data")
    IMAGE_DIR_NAME: str = "images"
    METADATA_FILENAME: str = "metadata.csv"
    TOP_K: int = 10
    RANKING_WEIGHTS: Dict[str, float] = {
        "intent_match": 0.4,      # Increased (candidates already filtered)
        "text_similarity": 0.2,   # Reduced (ranking only, not filtering)
        "occasion_score": 0.1,
        "price_fit": 0.2,
        "popularity": 0.1,
    }


settings = Settings()


def dataset_images_path() -> Path:
    candidate = settings.DATASET_PATH / settings.IMAGE_DIR_NAME
    if settings.IMAGE_DIR_NAME and candidate.exists():
        return candidate
    # fallback: if images live directly under DATASET_PATH (e.g., category subfolders)
    return settings.DATASET_PATH


def metadata_path() -> Path:
    return settings.DATASET_PATH / settings.METADATA_FILENAME
