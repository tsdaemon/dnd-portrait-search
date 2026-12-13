from .encoder import Encoder, Vectors
from .entities import Style

ANIME_PROMPTS = ["anime style illustration", "anime character, manga style", "cel shaded anime art"]
PAINTED_PROMPTS = ["realistic fantasy painting", "digital painting, concept art", "oil painting portrait"]
# Chosen for google/siglip2-base-patch16-384, check it again after changing the model
ANIME_MARGIN = 0.025


class StyleClassifier:
    """
    Guesses the style by comparing portraits with descriptions of styles.
    It can miss some anime portraits, so set the style of the source when the whole pack has the same one.
    """

    def __init__(
        self,
        encoder: Encoder,
        anime_prompts: list[str] = ANIME_PROMPTS,
        painted_prompts: list[str] = PAINTED_PROMPTS,
    ) -> None:
        self.anime = encoder.encode_texts(anime_prompts).mean(axis=0)
        self.painted = encoder.encode_texts(painted_prompts).mean(axis=0)

    def classify(self, vector: Vectors) -> Style:
        return Style.ANIME if vector @ (self.anime - self.painted) > ANIME_MARGIN else Style.PAINTED
