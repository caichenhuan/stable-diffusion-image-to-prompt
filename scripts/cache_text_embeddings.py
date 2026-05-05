from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from sd_image_to_prompt.data import load_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache prompt embeddings to an HDF5 file.")
    parser.add_argument("--manifest", type=Path, required=True, help="Training manifest CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Output .h5 file.")
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name or local path.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Embedding batch size.")
    parser.add_argument("--device", type=str, default="cpu", help="SentenceTransformer device.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest, require_prompt=True)
    prompts = manifest["prompt"].tolist()

    model = SentenceTransformer(args.model, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.output, "w") as handle:
        dataset = None
        for start in tqdm(range(0, len(prompts), args.batch_size), desc="Encoding prompts"):
            batch_prompts = prompts[start : start + args.batch_size]
            batch_embeddings = model.encode(
                batch_prompts,
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)

            if dataset is None:
                dataset = handle.create_dataset(
                    "embeddings",
                    shape=(len(prompts), batch_embeddings.shape[1]),
                    dtype="float32",
                    compression="gzip",
                )
            dataset[start : start + len(batch_embeddings)] = batch_embeddings

        handle.attrs["text_model"] = args.model
        handle.attrs["num_rows"] = len(prompts)

    print(f"Saved embeddings to {args.output}")


if __name__ == "__main__":
    main()
