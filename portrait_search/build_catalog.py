from portrait_search.catalog.ai_filter import ClassifierAIDetector
from portrait_search.catalog.encoder import SiglipEncoder
from portrait_search.catalog.entities import load_sources
from portrait_search.catalog.index import build_index
from portrait_search.catalog.style import StyleClassifier
from portrait_search.core.config import Config


def build_catalog() -> None:
    config = Config()
    sources = load_sources(config.catalog_sources_path)
    encoder = SiglipEncoder(config.catalog_encoder)
    detector = ClassifierAIDetector(config.catalog_ai_detector)
    index = build_index(sources, encoder, detector, StyleClassifier(encoder), config.catalog_folder)
    print(f"Indexed {len(index.portraits)} unique portraits from {len(sources)} sources.")
    print(f"Images rejected as AI-generated are listed in {config.catalog_folder / 'rejected.json'}.")


if __name__ == "__main__":
    build_catalog()
