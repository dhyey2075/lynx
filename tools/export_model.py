#!/usr/bin/env python3
"""Dev-time exporter for SigLIP 2 ONNX models (vision FP16, text FP32).

Users do not need Python at runtime; the app and CLI consume the exported ONNX
files and manifest.json directly.

Requirements (dev only):
    pip install torch transformers onnx onnxruntime onnxconverter-common pillow numpy

Examples:
    python tools/export_model.py --model base-256 --out models/exported/base-256
    python tools/export_model.py --model base-384 --out models/exported/base-384
    python tools/export_model.py --model so400m-384 --out models/exported/so400m-384
    python tools/export_model.py --model base-256 --out models/exported/base-256 --save-refs eval/refs --images-dir eval/images
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from PIL import Image, ImageOps

MODELS: Dict[str, Dict[str, object]] = {
    "base-256": {
        "hf_id": "google/siglip2-base-patch16-256",
        "model_id": "siglip2-base-patch16-256",
        "image_size": 256,
        "dim": 768,
    },
    "base-384": {
        "hf_id": "google/siglip2-base-patch16-384",
        "model_id": "siglip2-base-patch16-384",
        "image_size": 384,
        "dim": 768,
    },
    "so400m-384": {
        "hf_id": "google/siglip2-so400m-patch14-384",
        "model_id": "siglip2-so400m-patch14-384",
        "image_size": 384,
        "dim": 1152,
    },
}

DEFAULT_QUERIES = [
    "a red car on a rainy street",
    "a golden retriever playing in the grass",
    "mountain lake at sunset",
    "a cup of coffee on a wooden table",
    "city skyline at night with neon lights",
    "two people riding bicycles in a park",
    "snow covered pine trees in winter",
    "fresh fruit bowl in a bright kitchen",
    "a black and white street portrait",
    "waves crashing on a rocky beach",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class VisionWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model.get_image_features(pixel_values=pixel_values)


class TextWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_text_features(input_ids=input_ids)


def export_models(hf_id: str, model_id: str, image_size: int, dim: int, out_dir: Path, opset: int) -> None:
    from transformers import AutoModel, AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {hf_id}...")
    model = AutoModel.from_pretrained(hf_id, torch_dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(hf_id)

    vision_fp32 = out_dir / "vision_model_fp32.onnx"
    vision_fp16 = out_dir / "vision_model_fp16.onnx"
    text_fp32 = out_dir / "text_model.onnx"
    tokenizer_path = out_dir / "tokenizer.json"

    # Save tokenizer.json for Rust `tokenizers` crate
    tok = processor.tokenizer
    tok.save_pretrained(str(out_dir))
    if not tokenizer_path.exists():
        raise RuntimeError(f"Expected {tokenizer_path} to be created by save_pretrained")

    # Export vision FP32 then convert to FP16
    print(f"Exporting vision model ({image_size}x{image_size})...")
    dummy_pixels = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    vision_wrapper = VisionWrapper(model).eval()
    torch.onnx.export(
        vision_wrapper,
        (dummy_pixels,),
        str(vision_fp32),
        input_names=["pixel_values"],
        output_names=["pooler_output"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "pooler_output": {0: "batch_size"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    print("Converting vision model to FP16 (keeping I/O FP32)...")
    try:
        import onnx
        from onnxconverter_common import float16

        onnx_model = onnx.load(str(vision_fp32))
        onnx_fp16 = float16.convert_float_to_float16(onnx_model, keep_io_types=True)
        onnx.save(onnx_fp16, str(vision_fp16))
        vision_fp32.unlink(missing_ok=True)
    except ImportError:
        print("WARN: onnxconverter-common not installed; exporting vision FP16 via torch half fallback")
        vision_fp16_wrapper = VisionWrapper(model.half()).eval()
        torch.onnx.export(
            vision_fp16_wrapper,
            (dummy_pixels.half(),),
            str(vision_fp16),
            input_names=["pixel_values"],
            output_names=["pooler_output"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "pooler_output": {0: "batch_size"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
        vision_fp32.unlink(missing_ok=True)

    # Export text FP32
    print("Exporting text model (seq_len=64, FP32)...")
    dummy_ids = torch.zeros(1, 64, dtype=torch.int64)
    text_wrapper = TextWrapper(model.float()).eval()
    torch.onnx.export(
        text_wrapper,
        (dummy_ids,),
        str(text_fp32),
        input_names=["input_ids"],
        output_names=["pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "pooler_output": {0: "batch_size"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    manifest = {
        "model_id": model_id,
        "hf_repo": hf_id,
        "dim": dim,
        "image_size": image_size,
        "preprocess_version": 1,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "max_seq_len": 64,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "lowercase": True,
        "files": {
            "vision": {
                "filename": vision_fp16.name,
                "url": "",
                "sha256": sha256_file(vision_fp16),
                "size_bytes": vision_fp16.stat().st_size,
            },
            "text": {
                "filename": text_fp32.name,
                "url": "",
                "sha256": sha256_file(text_fp32),
                "size_bytes": text_fp32.stat().st_size,
            },
            "tokenizer": {
                "filename": tokenizer_path.name,
                "url": "",
                "sha256": sha256_file(tokenizer_path),
                "size_bytes": tokenizer_path.stat().st_size,
            },
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path}")


def save_reference_embeddings(hf_id: str, image_size: int, refs_dir: Path, images_dir: Path | None) -> None:
    from transformers import AutoModel, AutoProcessor

    refs_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(hf_id).to(device).eval()
    processor = AutoProcessor.from_pretrained(hf_id)

    # Text refs
    text_inputs = processor(
        text=[q.lower() for q in DEFAULT_QUERIES],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        text_embs = model.get_text_features(input_ids=text_inputs["input_ids"])
        text_embs = torch.nn.functional.normalize(text_embs, p=2, dim=-1).cpu().numpy()

    np.save(refs_dir / "text_refs.npy", text_embs)
    (refs_dir / "queries.json").write_text(json.dumps(DEFAULT_QUERIES, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(DEFAULT_QUERIES)} text reference embeddings to {refs_dir}")

    # Image refs
    if images_dir and images_dir.exists():
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
        img_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)[:10]
        if img_paths:
            imgs = []
            for p in img_paths:
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                im = im.resize((image_size, image_size), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                arr = (arr - 0.5) / 0.5
                imgs.append(arr.transpose(2, 0, 1))
            pixel_values = torch.from_numpy(np.stack(imgs)).to(device)
            with torch.no_grad():
                img_embs = model.get_image_features(pixel_values=pixel_values)
                img_embs = torch.nn.functional.normalize(img_embs, p=2, dim=-1).cpu().numpy()
            np.save(refs_dir / "image_refs.npy", img_embs)
            (refs_dir / "images.json").write_text(
                json.dumps([p.name for p in img_paths], indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved {len(img_paths)} image reference embeddings to {refs_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SigLIP 2 ONNX models for imgsearch")
    parser.add_argument("--model", choices=sorted(MODELS.keys()), default="base-256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--save-refs", type=Path, default=None, help="Directory to save reference embeddings")
    parser.add_argument("--images-dir", type=Path, default=None, help="Folder of images for reference embeddings")
    parser.add_argument("--refs-only", action="store_true", help="Skip ONNX export and only save reference embeddings")
    args = parser.parse_args()

    cfg = MODELS[args.model]
    if not args.refs_only:
        export_models(
            hf_id=str(cfg["hf_id"]),
            model_id=str(cfg["model_id"]),
            image_size=int(cfg["image_size"]),
            dim=int(cfg["dim"]),
            out_dir=args.out,
            opset=args.opset,
        )
    if args.save_refs is not None:
        save_reference_embeddings(
            hf_id=str(cfg["hf_id"]),
            image_size=int(cfg["image_size"]),
            refs_dir=args.save_refs,
            images_dir=args.images_dir,
        )


if __name__ == "__main__":
    main()
