from enum import StrEnum

import numpy as np
from PIL import Image

# Colors are counted on a small copy of the portrait, its middle weighs more because the character is there
SAMPLE_SIZE = (64, 96)
MAX_COLORS = 3
# Most portraits are dark, so black, grey and white have to take much more space to matter, while a red cloak on
# a dark background should be noticed
MIN_SHARE = 0.10
MIN_NEUTRAL_SHARES = {"black": 0.45, "grey": 0.45, "white": 0.3}


class Color(StrEnum):
    RED = "red"
    ORANGE = "orange"
    GOLD = "gold"
    GREEN = "green"
    TEAL = "teal"
    BLUE = "blue"
    PURPLE = "purple"
    PINK = "pink"
    BROWN = "brown"
    BLACK = "black"
    GREY = "grey"
    WHITE = "white"


# Upper bounds of hue in degrees
HUES = [
    (15, Color.RED),
    (40, Color.ORANGE),
    (70, Color.GOLD),
    (160, Color.GREEN),
    (195, Color.TEAL),
    (255, Color.BLUE),
    (300, Color.PURPLE),
    (340, Color.PINK),
    (361, Color.RED),
]


def get_colors(image: Image.Image) -> list[Color]:
    """Returns names of the main colors, the most prominent first."""
    hsv = np.asarray(image.resize(SAMPLE_SIZE).convert("HSV"), dtype=np.float32).reshape(-1, 3)
    hue, saturation, value = hsv[:, 0] * 360 / 255, hsv[:, 1] / 255, hsv[:, 2] / 255
    weights = _get_center_weights()
    chroma = saturation * value

    colorful = chroma >= 0.11
    shares = {
        Color.BLACK: weights[~colorful & (value < 0.3)].sum(),
        Color.GREY: weights[~colorful & (value >= 0.3) & (value < 0.75)].sum(),
        Color.WHITE: weights[~colorful & (value >= 0.75)].sum(),
    }
    # Dark or dull orange is what people call brown
    brown = colorful & (hue >= 10) & (hue < 50) & ((value < 0.6) | (saturation < 0.45))
    shares[Color.BROWN] = weights[brown].sum()
    start = 0
    for end, color in HUES:
        share = weights[colorful & ~brown & (hue >= start) & (hue < end)].sum()
        shares[color] = shares.get(color, 0) + share
        start = end

    # Compare with the minimum, otherwise black would always be the first
    prominence = {color: share / MIN_NEUTRAL_SHARES.get(color, MIN_SHARE) for color, share in shares.items()}
    main = sorted(prominence, key=lambda color: prominence[color], reverse=True)[:MAX_COLORS]
    return [color for color in main if prominence[color] >= 1] or main[:1]


def _get_center_weights() -> np.ndarray:
    width, height = SAMPLE_SIZE
    x = np.linspace(-1, 1, width)[None, :]
    y = np.linspace(-1, 1, height)[:, None]
    weights = np.exp(-(x**2) / 0.5 - y**2).reshape(-1)
    return weights / weights.sum()
