from dataclasses import asdict, dataclass, field
import hashlib
import json

CROP_SIZE: tuple[int, int] = (64, 64)   # (H, W) produced by segmentation
# Crops are uint8, shape (H, W, 3), BGR (OpenCV order). Keep this stated here once.


@dataclass(frozen=True)
class HistConfig:
    color_space: str = "rgb"                  # "hsv" | "lab" | "rgb"
    bins: tuple[int, int, int] = (16, 16, 16)  # number of bins per channel
    norm: str = "none"                          # "l1" | "l2" | "none"


@dataclass(frozen=True)
class FeatureConfig:
    enabled: tuple[str, ...] = ("hist",)    # order = concatenation order
    hist: HistConfig = field(default_factory=HistConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        return cls(**d)


DEFAULT_CONFIG = FeatureConfig()