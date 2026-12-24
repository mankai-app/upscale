#!/usr/bin/env python3
"""Compile upscale models into dist/ with zipped .mlpackage bundles and an AIO models.json."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

REQUIRED_FIELDS = {
    "id",
    "type",
    "name",
    "description",
    "localizations",
    "inputType",
    "inputDimension",
    "scaleFactor",
    "contextPixel",
    "speed",
    "mlpackage",
}
VALID_INPUT_TYPES = {"image", "multiArray"}
VALID_SPEEDS = {"fast", "medium", "slow"}


def normalize_repo(repo: str) -> str:
    """Normalize owner/repo or GitHub URL into 'owner/repo'."""
    value = repo.strip()
    match = re.match(
        r"^(?:https?://github\.com/|git@github\.com:)([^/]+/[^/]+?)(?:\.git)?/?$",
        value,
    )
    if match:
        value = match.group(1)
    else:
        value = value.strip("/")
        if value.endswith(".git"):
            value = value[:-4]

    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", value):
        raise ValueError(
            f"Invalid GitHub repository '{repo}'. Expected 'owner/repo' or a GitHub URL."
        )
    return value


def clean_dist_dir(dist_dir: Path) -> None:
    """Clear dist_dir contents while preserving any .git directory."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    for entry in dist_dir.iterdir():
        if entry.name == ".git":
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def zip_mlpackage(mlpackage_dir: Path, zip_path: Path) -> None:
    """Create a clean zip archive of an .mlpackage directory and verify integrity."""
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for root, dirs, files in os.walk(mlpackage_dir):
            dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
            for filename in sorted(files):
                if filename == ".DS_Store":
                    continue
                full_path = Path(root) / filename
                arcname = full_path.relative_to(mlpackage_dir.parent)
                zf.write(full_path, arcname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_file = zf.testzip()
        if bad_file is not None:
            raise RuntimeError(f"Corrupt zip entry '{bad_file}' in {zip_path}")


def validate_model_metadata(model_dir: Path, meta: dict[str, Any]) -> None:
    missing = REQUIRED_FIELDS - set(meta.keys())
    if missing:
        raise ValueError(
            f"{model_dir.name}/model.json is missing required fields: {sorted(missing)}"
        )
    if meta["id"] != model_dir.name:
        raise ValueError(
            f"Model id '{meta['id']}' does not match folder name '{model_dir.name}'"
        )
    if meta["type"] != "upscale":
        raise ValueError(
            f"{model_dir.name}/model.json has invalid type '{meta['type']}' (expected 'upscale')"
        )
    if meta["inputType"] not in VALID_INPUT_TYPES:
        raise ValueError(
            f"{model_dir.name}/model.json has invalid inputType '{meta['inputType']}'"
        )
    if meta["speed"] not in VALID_SPEEDS:
        raise ValueError(
            f"{model_dir.name}/model.json has invalid speed '{meta['speed']}'"
        )
    dim = meta["inputDimension"]
    if (
        not isinstance(dim, dict)
        or not isinstance(dim.get("width"), int)
        or not isinstance(dim.get("height"), int)
        or dim["width"] <= 0
        or dim["height"] <= 0
    ):
        raise ValueError(
            f"{model_dir.name}/model.json has invalid inputDimension: {dim}"
        )


def build_models(
    models_dir: Path,
    dist_dir: Path,
    repo: str | None = None,
    branch: str = "dist",
) -> list[dict[str, Any]]:
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    normalized_repo = normalize_repo(repo) if repo else None
    clean_dist_dir(dist_dir)

    model_dirs = sorted(
        p for p in models_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not model_dirs:
        raise RuntimeError(f"No model directories found in {models_dir}")

    compiled_models: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for model_dir in model_dirs:
        meta_path = model_dir / "model.json"
        license_path = model_dir / "LICENSE"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing model.json in {model_dir}")
        if not license_path.is_file():
            raise FileNotFoundError(f"Missing LICENSE in {model_dir}")

        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        validate_model_metadata(model_dir, meta)

        model_id = meta["id"]
        if model_id in seen_ids:
            raise ValueError(f"Duplicate model id: '{model_id}'")
        seen_ids.add(model_id)

        mlpackage_name = meta["mlpackage"]
        mlpackage_dir = model_dir / mlpackage_name
        if (
            not mlpackage_dir.is_dir()
            or not (mlpackage_dir / "Manifest.json").is_file()
        ):
            raise FileNotFoundError(
                f"Invalid or missing .mlpackage bundle: {mlpackage_dir}"
            )

        out_model_dir = dist_dir / model_id
        out_model_dir.mkdir(parents=True, exist_ok=True)

        zip_name = f"{mlpackage_name}.zip"
        zip_path = out_model_dir / zip_name
        zip_mlpackage(mlpackage_dir, zip_path)
        shutil.copy2(license_path, out_model_dir / "LICENSE")

        compiled_meta = dict(meta)
        if normalized_repo:
            encoded_branch = quote(branch, safe="/")
            encoded_id = quote(model_id, safe="")
            encoded_zip = quote(zip_name, safe="")
            compiled_meta["downloadUrl"] = (
                f"https://raw.githubusercontent.com/{normalized_repo}/"
                f"{encoded_branch}/{encoded_id}/{encoded_zip}"
            )

        (out_model_dir / "model.json").write_text(
            json.dumps(compiled_meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        compiled_models.append(compiled_meta)

        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"Compiled {model_id}: {zip_name} ({size_mb:.2f} MB)")

    aio_path = dist_dir / "models.json"
    aio_path.write_text(
        json.dumps({"models": compiled_models}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {aio_path} with {len(compiled_models)} models")
    return compiled_models


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Compile models from models/ into dist/, zipping each .mlpackage and "
            "generating an all-in-one models.json catalog."
        )
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY"),
        help=(
            "GitHub repository ('owner/repo' or GitHub URL) used to generate downloadUrl "
            "(defaults to GITHUB_REPOSITORY env var if set)"
        ),
    )
    parser.add_argument(
        "--branch",
        default=os.environ.get("DIST_BRANCH", "dist"),
        help="Target branch where dist/ is published as the repo root (default: dist)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=repo_root / "models",
        help="Source models directory (default: ./models)",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=repo_root / "dist",
        help="Output directory (default: ./dist)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build_models(
            models_dir=args.models_dir.resolve(),
            dist_dir=args.dist_dir.resolve(),
            repo=args.repo,
            branch=args.branch,
        )
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
