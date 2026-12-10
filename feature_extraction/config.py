from dataclasses import asdict, dataclass, field
from typing import Any, Optional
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
class LBPConfig:
    """Parameters for uniform Local Binary Pattern spatial histograms."""

    radius: int = 1
    n_points: int = 8
    method: str = "uniform"
    grid: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GaborConfig:
    """Parameters for Gabor filter bank spatial energy features."""

    orientations: int = 6
    wavelengths: tuple[float, ...] = (4.0, 6.0, 10.0)
    grid: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GaborConfig":
        d = d.copy()
        if "wavelengths" in d:
            d["wavelengths"] = tuple(d["wavelengths"])
        return cls(**d)


@dataclass(frozen=True)
class DigitConfig:
    """Parameters for left-digit and inner-pictogram structural features."""

    zoning_grids: tuple[int, ...] = (4, 6)
    profile_bins: int = 16
    crossing_lines: int = 6
    inner_zoning_grid: int = 4
    use_skeleton: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DigitConfig":
        d = d.copy()
        if "zoning_grids" in d:
            d["zoning_grids"] = tuple(d["zoning_grids"])
        return cls(**d)


@dataclass(frozen=True)
class FeatureStep:
    """One extractor invocation in a composable feature pipeline.

    ``source`` options (see ``ImageContext.resolve`` in feature_set.py):
        "raw"              original image crop, no mask
        "masked"           original image crop + segmentation mask
        "canonical_sign"   sign cropped and warped (Triangles are transformed into equilateral) to 80x80
        "canonical_inner"  inner pictogram cropped, contrast-normalised, resized to 48x48
        "canonical_digit"  left digit binarized, cropped, and centered on 32x32
    """

    extractor: str
    source: str = "raw"  # "raw" | "masked" | "canonical_sign" | "canonical_inner" | "canonical_digit"
    config: Any = None
    alias: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureStep":
        d = d.copy()
        cfg = d.get("config")
        if isinstance(cfg, dict):
            extractor = d.get("extractor")
            if extractor == "hist":
                d["config"] = HistConfig(**cfg)
            elif extractor == "hog":
                d["config"] = HoGConfig(**cfg)
            elif extractor == "digit":
                d["config"] = DigitConfig.from_dict(cfg)
            elif extractor == "lbp":
                d["config"] = LBPConfig(**cfg)
            elif extractor == "gabor":
                d["config"] = GaborConfig.from_dict(cfg)
        return cls(**d)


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
    inner_mask_ratio: float = 0.0
    drop_border_components: bool = False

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
    digit: DigitConfig = field(default_factory=DigitConfig)
    lbp: LBPConfig = field(default_factory=LBPConfig)
    gabor: GaborConfig = field(default_factory=GaborConfig)
    steps: tuple[FeatureStep, ...] | None = None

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
        if "digit" in d and isinstance(d["digit"], dict):
            d["digit"] = DigitConfig.from_dict(d["digit"])
        if "lbp" in d and isinstance(d["lbp"], dict):
            d["lbp"] = LBPConfig(**d["lbp"])
        if "gabor" in d and isinstance(d["gabor"], dict):
            d["gabor"] = GaborConfig.from_dict(d["gabor"])
        if d.get("steps") is not None:
            d["steps"] = tuple(
                FeatureStep.from_dict(s) if isinstance(s, dict) else s
                for s in d["steps"]
            )
        return cls(**d)


DEFAULT_CONFIG = FeatureConfig()