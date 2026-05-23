"""Dataset utilities for TB chest X-ray mini-project.

This module supports:
- Automatic download of Shenzhen and Montgomery datasets from Open-i endpoints.
- Optional ingestion of user-provided datasets under data/raw/custom.
- Extraction and normalization of folder layout.
- Manifest creation with image path + binary label.
- Stratified train/val/test splitting.
"""

from __future__ import annotations

import logging
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import requests

LOGGER = logging.getLogger(__name__)

MONTGOMERY_URL = "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip"
SHENZHEN_URL = "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip"


@dataclass
class DatasetPaths:
    raw_dir: Path
    processed_dir: Path
    manifest_csv: Path
    train_csv: Path
    val_csv: Path
    test_csv: Path


def ensure_directories(raw_dir: Path, processed_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)


def _download_file(url: str, destination: Path, timeout: int = 120, max_retries: int = 5) -> None:
    if destination.exists():
        LOGGER.info("Using cached file: %s", destination)
        return

    tmp_destination = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        existing_size = tmp_destination.stat().st_size if tmp_destination.exists() else 0
        headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}

        try:
            LOGGER.info(
                "Downloading %s -> %s (attempt %d/%d, resume_from=%d)",
                url,
                destination,
                attempt,
                max_retries,
                existing_size,
            )
            response = requests.get(url, stream=True, timeout=timeout, headers=headers)
            response.raise_for_status()

            if existing_size > 0 and response.status_code == 200:
                mode = "wb"
                existing_size = 0
            else:
                mode = "ab" if existing_size > 0 else "wb"
            with tmp_destination.open(mode) as fp:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fp.write(chunk)

            tmp_destination.replace(destination)
            return
        except requests.RequestException as exc:
            LOGGER.warning("Download attempt %d failed: %s", attempt, exc)
            if attempt == max_retries:
                raise


def _extract_zip(zip_path: Path, extract_to: Path) -> None:
    extract_to.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Extracting %s -> %s", zip_path, extract_to)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def _ensure_valid_archive(tag: str, url: str, archive_path: Path) -> bool:
    if not archive_path.exists():
        return False

    if zipfile.is_zipfile(archive_path):
        return True

    LOGGER.warning("Detected corrupted archive for %s at %s. Re-downloading.", tag, archive_path)
    archive_path.unlink(missing_ok=True)
    part_path = archive_path.with_suffix(archive_path.suffix + ".part")
    part_path.unlink(missing_ok=True)

    try:
        _download_file(url, archive_path)
    except requests.RequestException as exc:
        LOGGER.warning("Failed to repair %s archive: %s", tag, exc)
        return False

    return zipfile.is_zipfile(archive_path)


def _find_images(root: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [
        p for p in root.rglob("*")
        if p.suffix.lower() in exts and "__MACOSX" not in p.parts
    ]


def _label_from_filename(path: Path) -> int | None:
    """Extract label from NLM CXR naming convention: *_0.png=normal, *_1.png=TB."""
    stem = path.stem  # e.g. 'MCUCXR_0001_0'
    if stem.endswith("_0"):
        return 0
    if stem.endswith("_1"):
        return 1
    return None


def _normalize_case_label(name: str) -> int:
    lower = name.lower()
    tb_terms = ["tb", "tuberculosis", "abnormal", "abn"]
    normal_terms = ["normal", "norm"]

    if any(token in lower for token in tb_terms):
        return 1
    if any(token in lower for token in normal_terms):
        return 0

    raise ValueError(f"Unable to infer label from path: {name}")


def _copy_to_processed(images: list[Path], label: int, target_root: Path, source_tag: str) -> list[Dict[str, str | int]]:
    label_dir = target_root / ("tb" if label == 1 else "normal")
    label_dir.mkdir(parents=True, exist_ok=True)

    rows: list[Dict[str, str | int]] = []
    for img in images:
        out_name = f"{source_tag}_{img.name}"
        dst = label_dir / out_name
        if not dst.exists():
            shutil.copy2(img, dst)
        rows.append({"image_path": str(dst), "label": label})
    return rows


def prepare_datasets(
    raw_dir: str | Path,
    processed_dir: str | Path,
    redownload: bool = False,
    allow_partial: bool = True,
) -> pd.DataFrame:
    """Download/extract datasets and create unified processed folders.

    Returns a DataFrame with columns: image_path, label.
    """
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    ensure_directories(raw_path, proc_path)

    custom_dir = raw_path / "custom"
    custom_images = _find_images(custom_dir) if custom_dir.exists() else []

    mont_zip = raw_path / "NLM-MontgomeryCXRSet.zip"
    shen_zip = raw_path / "ChinaSet_AllFiles.zip"

    if redownload:
        for archive in [mont_zip, shen_zip]:
            if archive.exists():
                archive.unlink()

    dataset_specs = [
        ("mont", MONTGOMERY_URL, mont_zip),
        ("shen", SHENZHEN_URL, shen_zip),
    ]

    available_archives: dict[str, Path] = {}
    for tag, url, archive_path in dataset_specs:
        if archive_path.exists():
            if _ensure_valid_archive(tag, url, archive_path):
                available_archives[tag] = archive_path
            continue
        try:
            _download_file(url, archive_path)
            if _ensure_valid_archive(tag, url, archive_path):
                available_archives[tag] = archive_path
        except requests.RequestException as exc:
            LOGGER.warning("Skipping %s dataset due to download error: %s", tag, exc)

    if not available_archives and not custom_images:
        raise RuntimeError("No datasets are available. Check network and retry.")

    mont_dir = raw_path / "montgomery"
    shen_dir = raw_path / "shenzhen"

    if redownload and mont_dir.exists():
        shutil.rmtree(mont_dir)
    if redownload and shen_dir.exists():
        shutil.rmtree(shen_dir)

    if "mont" in available_archives and (not mont_dir.exists() or not any(mont_dir.iterdir())):
        _extract_zip(mont_zip, mont_dir)
    if "shen" in available_archives and (not shen_dir.exists() or not any(shen_dir.iterdir())):
        _extract_zip(shen_zip, shen_dir)

    processed_images = proc_path / "images"
    processed_images.mkdir(parents=True, exist_ok=True)

    rows: list[Dict[str, str | int]] = []

    enabled_roots: list[tuple[Path, str]] = []
    if "mont" in available_archives:
        enabled_roots.append((mont_dir, "mont"))
    if "shen" in available_archives:
        enabled_roots.append((shen_dir, "shen"))
    if custom_images:
        LOGGER.info("custom: %d images found under %s", len(custom_images), custom_dir)
        enabled_roots.append((custom_dir, "custom"))

    if not allow_partial and not ({"mont", "shen"} <= set(available_archives.keys())):
        raise RuntimeError("Both Shenzhen and Montgomery datasets are required, but one is unavailable.")

    for dataset_root, tag in enabled_roots:
        image_candidates = _find_images(dataset_root)
        if not image_candidates:
            raise RuntimeError(f"No images found under {dataset_root}")

        normal_images: list[Path] = []
        tb_images: list[Path] = []
        for p in image_candidates:
            lbl = _label_from_filename(p)
            if lbl == 0:
                normal_images.append(p)
            elif lbl == 1:
                tb_images.append(p)
            else:
                # Fallback: try folder-name heuristic for non-standard datasets
                if _safe_is_label(p, expected=0):
                    normal_images.append(p)
                elif _safe_is_label(p, expected=1):
                    tb_images.append(p)

        LOGGER.info("%s: %d normal, %d TB images found", tag, len(normal_images), len(tb_images))
        rows.extend(_copy_to_processed(normal_images, 0, processed_images, tag))
        rows.extend(_copy_to_processed(tb_images, 1, processed_images, tag))

    manifest = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    if manifest.empty:
        raise RuntimeError("Manifest is empty. Check dataset extraction and labeling rules.")

    return manifest


def _safe_is_label(path: Path, expected: int) -> bool:
    for token in [path.name, path.parent.name, str(path.parent.parent.name) if path.parent.parent else ""]:
        try:
            if _normalize_case_label(token) == expected:
                return True
        except ValueError:
            continue
    return False


def make_splits(
    manifest: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val/test splits from manifest."""
    train_df, test_df = train_test_split(
        manifest,
        test_size=test_size,
        random_state=random_state,
        stratify=manifest["label"],
    )

    effective_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=effective_val_size,
        random_state=random_state,
        stratify=train_df["label"],
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: str | Path,
) -> DatasetPaths:
    processed = Path(processed_dir)
    manifest_csv = processed / "manifest.csv"
    train_csv = processed / "train.csv"
    val_csv = processed / "val.csv"
    test_csv = processed / "test.csv"

    full_df = pd.concat([train_df, val_df, test_df], axis=0).reset_index(drop=True)
    full_df.to_csv(manifest_csv, index=False)
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    return DatasetPaths(
        raw_dir=processed.parent / "raw",
        processed_dir=processed,
        manifest_csv=manifest_csv,
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
    )


def class_weights_from_df(df: pd.DataFrame) -> Dict[int, float]:
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=df["label"].values)
    return {cls: float(w) for cls, w in zip(classes, weights)}


def build_dataset_artifacts(
    raw_dir: str | Path,
    processed_dir: str | Path,
    random_state: int = 42,
    redownload: bool = False,
    allow_partial: bool = True,
) -> Tuple[DatasetPaths, Dict[int, float]]:
    manifest = prepare_datasets(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        redownload=redownload,
        allow_partial=allow_partial,
    )
    train_df, val_df, test_df = make_splits(manifest=manifest, random_state=random_state)
    paths = save_splits(train_df, val_df, test_df, processed_dir=processed_dir)
    class_weights = class_weights_from_df(train_df)

    LOGGER.info(
        "Dataset prepared: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    return paths, class_weights
