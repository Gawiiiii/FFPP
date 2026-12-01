"""Check external FFPP assets without importing torch or loading any weights."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd_model", default="assets/stable-diffusion-2-base")
    parser.add_argument("--source_dir")
    args = parser.parse_args()
    required = []
    fr_root = Path("assets/face_recognition_models")
    for filename in ("facenet.py", "ir152.py", "irse.py", "facenet.pth", "ir152.pth", "irse50.pth", "mobile_face.pth"):
        required.append(fr_root / filename)
    for filename in ("005869.jpg", "085807.jpg", "116481.jpg", "169284.jpg"):
        required.append(Path("assets/target_images") / filename)
    for filename in ("008793.jpg", "047073.jpg", "055622.jpg", "166607.jpg"):
        required.append(Path("assets/test_images") / filename)

    sd_root = Path(args.sd_model)
    required.append(sd_root / "model_index.json")
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    components = {"scheduler", "tokenizer", "text_encoder", "unet", "vae"}
    model_index = sd_root / "model_index.json"
    if model_index.is_file():
        with model_index.open() as handle:
            config = json.load(handle)
        components.update(
            key for key, value in config.items()
            if not key.startswith("_") and isinstance(value, list)
            and len(value) == 2 and value[0] is not None
        )
    for name in sorted(components):
        directory = sd_root / name
        if not directory.is_dir() or not any(directory.iterdir()):
            missing.append(str(directory))

    if args.source_dir:
        source = Path(args.source_dir)
        images = sorted(p for p in source.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"})
        if not images:
            missing.append(f"images in {source}")
        stems = [p.stem for p in images]
        if len(stems) != len(set(stems)):
            raise SystemExit("Duplicate image stems: rename them before caching/inference.")
    if missing:
        print("Missing or empty external assets:")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(1)
    print("Asset layout OK. This checks presence, not weight integrity or benchmark splits.")


if __name__ == "__main__":
    main()
