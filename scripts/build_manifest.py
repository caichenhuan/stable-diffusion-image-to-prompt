from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an image/prompt manifest CSV.")
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory that contains images.")
    parser.add_argument("--prompt-file", type=Path, required=True, help="CSV or parquet file with prompts.")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest CSV path.")
    parser.add_argument(
        "--prompt-column",
        type=str,
        default="prompt",
        help="Column in the prompt file that stores the prompt text.",
    )
    parser.add_argument(
        "--id-column",
        type=str,
        default=None,
        help="Optional column used to join prompts to image file stems.",
    )
    parser.add_argument(
        "--absolute-paths",
        action="store_true",
        help="Write absolute image paths instead of paths relative to the output manifest.",
    )
    return parser.parse_args()


def load_prompt_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported prompt file format: {path}")


def collect_images(image_dir: Path) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for image_path in sorted(image_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            sample_id: object = int(image_path.stem)
        except ValueError:
            sample_id = image_path.stem
        records.append({"sample_id": sample_id, "image_path": image_path.resolve()})

    if not records:
        raise ValueError(f"No images found under {image_dir}")
    return pd.DataFrame.from_records(records)


def main() -> None:
    args = parse_args()

    prompt_df = load_prompt_table(args.prompt_file)
    if args.prompt_column not in prompt_df.columns:
        raise ValueError(f"Missing prompt column: {args.prompt_column}")

    prompt_df = prompt_df.copy()
    if args.id_column is None:
        prompt_df.insert(0, "sample_id", range(len(prompt_df)))
    else:
        if args.id_column not in prompt_df.columns:
            raise ValueError(f"Missing id column: {args.id_column}")
        prompt_df = prompt_df.rename(columns={args.id_column: "sample_id"})

    prompt_df = prompt_df[["sample_id", args.prompt_column]].rename(columns={args.prompt_column: "prompt"})
    image_df = collect_images(args.image_dir)

    manifest = image_df.merge(prompt_df, on="sample_id", how="inner").sort_values("sample_id").reset_index(drop=True)
    if manifest.empty:
        raise ValueError("Image/prompt join produced no rows. Check ids and file names.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.absolute_paths:
        manifest["image_path"] = manifest["image_path"].astype(str)
    else:
        base_dir = args.output.parent.resolve()
        manifest["image_path"] = manifest["image_path"].map(lambda path: os.path.relpath(path, start=base_dir))

    manifest.to_csv(args.output, index=False)
    print(f"Saved {len(manifest)} rows to {args.output}")


if __name__ == "__main__":
    main()
