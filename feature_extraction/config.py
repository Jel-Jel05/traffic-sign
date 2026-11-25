from dataclasses import asdict, dataclass, field
from typing import Optional
from common import IMG_SIZE

CROP_SIZE: tuple[int, int] = (IMG_SIZE, IMG_SIZE)   # (H, W) produced by segmentation
# Crops are uint8, shape (H, W, 3), BGR (OpenCV order). Keep this stated here once.


@dataclass(frozen=True)
class MaskConfig:
    """Do we apply a segmentation mask to the crop before feature extraction?"""

    apply: bool = False
    source: str = "auto"  # "auto" -> nearest upstream mask-provider;
                           #            or explicit upstream stage_id

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class HistConfig:
    color_space: str = "rgb"                  # "hsv" | "lab" | "rgb"
    bins: tuple[int, int, int] = (16, 16, 16)  # number of bins per channel
    norm: str = "none"                          # "l1" | "l2" | "none"


@dataclass(frozen=True)
class HoGConfig:
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)


@dataclass(frozen=True)
class CanonicalConfig:
    """Parameters for sign, inner-pictogram and left-digit normalization."""

    sign_size: int = 80
    inner_size: int = 48
    left_digit_size: int = 32

    sign_padding: int = 4
    inner_padding: int = 3
    digit_padding: float = 0.12

    triangle_margin: float = 0.10
    triangle_confidence_min: float = 0.0

    sauvola_window: int = 15
    sauvola_k: float = 0.20
    otsu_fallback: bool = True
    min_ink_component_area: int = 10
    morph_kernel_size: int = 3

    digit_split_fraction: float = 0.50
    split_valley_width: int = 5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CanonicalConfig":
        return cls(**d)


@dataclass(frozen=True)
class FeatureConfig:
    enabled: tuple[str, ...] = ("hist", "hog")    # order = concatenation order
    hist: HistConfig = field(default_factory=HistConfig)
    hog: HoGConfig = field(default_factory=HoGConfig)
    canonical: CanonicalConfig = field(default_factory=CanonicalConfig)
    mask: Optional[MaskConfig] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        # Reconstruct nested config fields as dataclass instances
        d = d.copy()
        if "hist" in d and isinstance(d["hist"], dict):
            d["hist"] = HistConfig(**d["hist"])
        if "hog" in d and isinstance(d["hog"], dict):
            d["hog"] = HoGConfig(**d["hog"])
        if "canonical" in d and isinstance(d["canonical"], dict):
            d["canonical"] = CanonicalConfig(**d["canonical"])
        if "mask" in d and isinstance(d["mask"], dict):
            d["mask"] = MaskConfig(**d["mask"])
        return cls(**d)


DEFAULT_CONFIG = FeatureConfig()