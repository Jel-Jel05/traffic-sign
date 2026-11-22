from dataclasses import asdict, dataclass, field
from typing import Optional
from traffic_sign.common import IMG_SIZE
import hashlib
import json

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
class FeatureConfig:
    enabled: tuple[str, ...] = ("hist", "hog")    # order = concatenation order
    hist: HistConfig = field(default_factory=HistConfig)
    hog: HoGConfig = field(default_factory=HoGConfig)
    mask: Optional[MaskConfig] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        return cls(**d)


DEFAULT_CONFIG = FeatureConfig()