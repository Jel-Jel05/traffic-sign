"""Dataset folder access for the Traffic Sign Processing Laboratory.

The lab runs locally, so a dataset is simply a folder on this machine.  This
module indexes image files, serves safe root-relative paths, caches thumbnails
and remembers recently used folders.  It never copies or modifies source
images.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2

LAB_DIR = Path(__file__).resolve().parent
REPO_PARENT = LAB_DIR.parent.parent
if str(REPO_PARENT) not in sys.path:
    sys.path.insert(0, str(REPO_PARENT))

from traffic_sign.common import CLASS_NAMES  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_INDEX_FILES = 20000
MAX_WALK_DEPTH = 8
MAX_LISTED_DIRS = 500
CONFIG_PATH = LAB_DIR / "lab_config.json"
CACHE_DIR = LAB_DIR / "cache"
THUMB_DIR = CACHE_DIR / "thumbs"
RECENT_LIMIT = 8


class DatasetError(Exception):
    """A user-facing dataset or filesystem problem."""

    def __init__(self, message: str, *, suggestion: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


def _empty_config() -> dict[str, Any]:
    return {"last_root": None, "recent_roots": []}


def load_config() -> dict[str, Any]:
    config = _empty_config()
    if CONFIG_PATH.is_file():
        try:
            raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                config["last_root"] = raw.get("last_root") or None
                recent = raw.get("recent_roots")
                if isinstance(recent, list):
                    config["recent_roots"] = [
                        str(item) for item in recent if isinstance(item, str)
                    ][:RECENT_LIMIT]
        except (OSError, ValueError):
            pass
    suggested = REPO_PARENT.parent / "Training Set"
    config["suggested_root"] = str(suggested) if suggested.is_dir() else None
    config["class_names"] = {str(key): value for key, value in CLASS_NAMES.items()}
    config["allowed_extensions"] = sorted(IMAGE_EXTENSIONS)
    return config


def save_config(config: dict[str, Any]) -> None:
    payload = {
        "last_root": config.get("last_root"),
        "recent_roots": config.get("recent_roots", []),
    }
    try:
        CONFIG_PATH.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    except OSError:
        # Remembering a folder is a convenience, never a hard failure.
        pass


def remember_root(root: Path) -> dict[str, Any]:
    config = load_config()
    text = str(root)
    recent = [item for item in config["recent_roots"] if item != text]
    recent.insert(0, text)
    config["last_root"] = text
    config["recent_roots"] = recent[:RECENT_LIMIT]
    save_config(config)
    return load_config()


def resolve_root(root_value: str | None) -> Path:
    if not root_value or not str(root_value).strip():
        raise DatasetError(
            "No dataset folder was provided.",
            suggestion="Enter or browse to a folder that contains images.",
        )
    raw = Path(str(root_value)).expanduser()
    try:
        root = raw.resolve(strict=True)
    except OSError as exc:
        raise DatasetError(f"Dataset folder not found: {raw}") from exc
    if not root.is_dir():
        raise DatasetError(f"Not a folder: {root}")
    if not os.access(root, os.R_OK | os.X_OK):
        raise DatasetError(f"Dataset folder is not readable: {root}")
    return root


def resolve_image(root_value: str | None, rel_value: str | None) -> Path:
    root = resolve_root(root_value)
    rel = str(rel_value or "")
    if not rel or "\x00" in rel:
        raise DatasetError("No image was selected.")
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise DatasetError("Image paths must be relative to the dataset folder.")
    try:
        candidate = (root / rel_path).resolve(strict=True)
    except OSError as exc:
        raise DatasetError("The selected image no longer exists.") from exc
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise DatasetError("The selected image is outside the dataset folder.") from exc
    if not candidate.is_file():
        raise DatasetError("The selected path is not a file.")
    if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
        raise DatasetError(
            f"Unsupported file type {candidate.suffix or '(none)'}.",
            suggestion="Use PNG, JPG, or JPEG images.",
        )
    return candidate


def classify_rel(rel: str) -> tuple[int | None, str]:
    parts = Path(rel).parts
    if len(parts) > 1:
        head = parts[0]
        if head.isdigit() and int(head) in CLASS_NAMES:
            class_id = int(head)
            return class_id, str(CLASS_NAMES[class_id])
        return None, head
    return None, "Unlabelled"


def index_dataset(root_value: str | None) -> dict[str, Any]:
    root = resolve_root(root_value)
    images: list[dict[str, Any]] = []
    class_counts: dict[str, dict[str, Any]] = {}
    truncated = False
    skipped = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames if not name.startswith(".")
        )
        base = Path(dirpath)
        try:
            rel_dir = base.relative_to(root)
        except ValueError:
            dirnames[:] = []
            continue
        if len(rel_dir.parts) >= MAX_WALK_DEPTH:
            dirnames[:] = []

        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            suffix = Path(filename).suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                continue
            rel = (
                (rel_dir / filename).as_posix()
                if rel_dir.parts
                else filename
            )
            path = base / filename
            try:
                stat = path.stat()
            except OSError:
                skipped += 1
                continue
            if stat.st_size <= 0:
                skipped += 1
                continue
            class_id, class_name = classify_rel(rel)
            entry = {
                "rel": rel,
                "name": filename,
                "class_id": class_id,
                "class_name": class_name,
                "size": int(stat.st_size),
                "mtime": int(stat.st_mtime),
            }
            images.append(entry)
            key = str(class_id) if class_id is not None else class_name
            bucket = class_counts.setdefault(
                key,
                {
                    "id": class_id,
                    "name": class_name,
                    "count": 0,
                },
            )
            bucket["count"] += 1
            if len(images) >= MAX_INDEX_FILES:
                truncated = True
                break
        if truncated:
            break

    images.sort(key=lambda item: (item["name"].lower(), item["rel"].lower()))
    classes = sorted(
        class_counts.values(),
        key=lambda item: (item["id"] is None, item["id"] if item["id"] is not None else 0, item["name"]),
    )
    return {
        "root": str(root),
        "name": root.name or str(root),
        "total": len(images),
        "truncated": truncated,
        "skipped": skipped,
        "classes": classes,
        "images": images,
        "limits": {"max_files": MAX_INDEX_FILES, "max_depth": MAX_WALK_DEPTH},
    }


def image_meta(root_value: str | None, rel_value: str | None) -> dict[str, Any]:
    path = resolve_image(root_value, rel_value)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise DatasetError("This image could not be decoded.", suggestion="Try another file.")
    class_id, class_name = classify_rel(str(rel_value))
    stat = path.stat()
    return {
        "rel": Path(str(rel_value)).as_posix(),
        "name": path.name,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        "size": int(stat.st_size),
        "mtime": int(stat.st_mtime),
        "class_id": class_id,
        "class_name": class_name,
    }


def thumbnail_path(root_value: str | None, rel_value: str | None, size: int = 160) -> Path:
    path = resolve_image(root_value, rel_value)
    size = max(48, min(512, int(size or 160)))
    stat = path.stat()
    key = hashlib.sha1(
        f"{path}|{stat.st_mtime_ns}|{stat.st_size}|{size}|thumb-v1".encode("utf-8")
    ).hexdigest()
    target = THUMB_DIR / f"{key}.jpg"
    if target.is_file():
        return target

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise DatasetError("This image could not be decoded for its thumbnail.")
    height, width = image.shape[:2]
    scale = min(1.0, size / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise DatasetError("Could not build a thumbnail for this image.")
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            dir=THUMB_DIR, prefix=".tmp-", suffix=".jpg", delete=False
        ) as handle:
            handle.write(encoded.tobytes())
            temp_name = handle.name
        os.replace(temp_name, target)
    finally:
        if temp_name and os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass
    return target


def list_directories(path_value: str | None) -> dict[str, Any]:
    if path_value and str(path_value).strip():
        raw = Path(str(path_value)).expanduser()
    else:
        raw = Path.home()
    try:
        target = raw.resolve(strict=True)
    except OSError as exc:
        raise DatasetError(f"Folder not found: {raw}") from exc
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise DatasetError(f"Not a folder: {target}")
    try:
        entries = sorted(target.iterdir(), key=lambda item: item.name.lower())
    except OSError as exc:
        raise DatasetError(f"Cannot read folder: {target}") from exc

    directories = []
    for child in entries:
        if child.name.startswith("."):
            continue
        try:
            if not child.is_dir():
                continue
        except OSError:
            continue
        image_count = 0
        subdir_count = 0
        try:
            with os.scandir(child) as scan:
                for item in scan:
                    try:
                        if item.is_dir(follow_symlinks=False):
                            subdir_count += 1
                        elif (
                            not item.name.startswith(".")
                            and Path(item.name).suffix.lower() in IMAGE_EXTENSIONS
                        ):
                            image_count += 1
                    except OSError:
                        continue
        except OSError:
            pass
        directories.append(
            {
                "name": child.name,
                "path": str(child),
                "images": image_count,
                "dirs": subdir_count,
            }
        )
        if len(directories) >= MAX_LISTED_DIRS:
            break

    direct_images = 0
    try:
        with os.scandir(target) as scan:
            for item in scan:
                if (
                    item.is_file(follow_symlinks=False)
                    and not item.name.startswith(".")
                    and Path(item.name).suffix.lower() in IMAGE_EXTENSIONS
                ):
                    direct_images += 1
    except OSError:
        pass

    parent = target.parent if target.parent != target else None
    return {
        "path": str(target),
        "name": target.name or str(target),
        "parent": str(parent) if parent else None,
        "direct_images": direct_images,
        "dirs": directories,
        "truncated": len(directories) >= MAX_LISTED_DIRS,
    }


def file_url(root: Path, rel: str, kind: str = "file", size: int = 160) -> str:
    query = f"root={quote(str(root))}&rel={quote(rel)}"
    if kind == "thumb":
        query += f"&size={int(size)}"
    return f"/api/dataset/{kind}?{query}"
