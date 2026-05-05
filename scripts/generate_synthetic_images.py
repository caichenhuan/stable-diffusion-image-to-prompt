from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic images from a prompt file.")
    parser.add_argument("--prompt-file", type=Path, required=True, help="CSV or parquet prompt file.")
    parser.add_argument("--prompt-column", type=str, default="prompt", help="Prompt column name.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save images and manifest.")
    parser.add_argument(
        "--model-id",
        type=str,
        default="stabilityai/stable-diffusion-2",
        help="Diffusers model id.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument("--steps", type=int, default=35, help="Number of diffusion steps.")
    parser.add_argument("--guidance-scale", type=float, default=9.0, help="Classifier-free guidance scale.")
    parser.add_argument("--height", type=int, default=512, help="Image height.")
    parser.add_argument("--width", type=int, default=512, help="Image width.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick experiments.")
    return parser.parse_args()


def load_prompt_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported prompt file format: {path}")


def main() -> None:
    args = parse_args()
    prompt_df = load_prompt_table(args.prompt_file)
    if args.prompt_column not in prompt_df.columns:
        raise ValueError(f"Missing prompt column: {args.prompt_column}")

    prompt_df = prompt_df[[args.prompt_column]].rename(columns={args.prompt_column: "prompt"}).copy()
    if args.limit is not None:
        prompt_df = prompt_df.head(args.limit).copy()
    prompt_df.insert(0, "sample_id", range(len(prompt_df)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    generator = torch.Generator(device=device).manual_seed(args.seed)

    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    prompts = prompt_df["prompt"].tolist()
    for start in tqdm(range(0, len(prompts), args.batch_size), desc="Generating images"):
        batch_prompts = prompts[start : start + args.batch_size]
        batch_images = pipe(
            batch_prompts,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        ).images

        for offset, image in enumerate(batch_images):
            sample_id = start + offset
            image_path = images_dir / f"{sample_id:06d}.png"
            image.save(image_path)
            records.append(
                {
                    "sample_id": sample_id,
                    "image_path": str(image_path.relative_to(args.output_dir)),
                    "prompt": batch_prompts[offset],
                }
            )

    manifest = pd.DataFrame.from_records(records)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    print(f"Saved {len(manifest)} generated samples to {args.output_dir}")


if __name__ == "__main__":
    main()
