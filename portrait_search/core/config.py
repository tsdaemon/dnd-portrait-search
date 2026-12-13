from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .enums import DistanceType, EmbedderType, SplitterType


class Config(BaseSettings):
    mongodb_uri: str = Field(default=None, alias="MONGODB_URI")
    mongodb_database_name: str = Field(default=None, alias="MONGODB_DATABASE_NAME")

    openai_api_key: str = Field(default=None, alias="OPENAI_API_KEY")

    local_data_folder: Path = Field(default=Path(".data"), alias="LOCAL_DATA_FOLDER")

    data_sources_config_path: Path = Field(
        default=Path("portrait_search/data_sources/config.yaml"), alias="DATA_SOURCES_CONFIG_PATH"
    )
    nexusmods_api_key: str = Field(default=None, alias="NEXUSMODS_API_KEY")

    embedder_type: EmbedderType = Field(
        default=EmbedderType.INSTRUCTOR_LARGE_PATHFINDER_CHARACTER_INSTRUCTIONS, alias="EMBEDDER_TYPE"
    )
    splitter_type: SplitterType = Field(
        default=SplitterType.LANGCHAIN_RECURSIVE_TEXT_SPLITTER_CHUNK_160_OVERLAP_40, alias="SPLITTER_TYPE"
    )
    distance_type: DistanceType = Field(default=DistanceType.COSINE, alias="DISTANCE_TYPE")

    experiment: str = Field(default=None, alias="EXPERIMENT")

    catalog_sources_path: Path = Field(default=Path("sources.yaml"), alias="CATALOG_SOURCES_PATH")
    # Folders of games with archives that `task packs` unpacks
    packs_folder: Path = Field(default=Path(".data/packs"), alias="PACKS_FOLDER")
    catalog_encoder: str = Field(default="google/siglip2-base-patch16-384", alias="CATALOG_ENCODER")
    catalog_ai_detector: str = Field(default="haywoodsloan/ai-image-detector-deploy", alias="CATALOG_AI_DETECTOR")

    # Any server with an OpenAI-compatible API and a vision model, scripts/with-llama-server.sh runs one
    tagger_url: str = Field(default="http://127.0.0.1:8766", alias="TAGGER_URL")

    # ComfyUI with Wan 2.2, scripts/comfyui-server.sh runs it
    comfyui_url: str = Field(default="http://127.0.0.1:8189", alias="COMFYUI_URL")

    # Settings without a default are only needed by some of the commands, so they may stay empty
    model_config = SettingsConfigDict(str_strip_whitespace=True, validate_default=False)

    @property
    def catalog_folder(self) -> Path:
        return self.local_data_folder / "catalog"
