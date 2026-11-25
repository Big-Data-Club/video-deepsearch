"""Offline 1-tensor-at-a-time INT8 converter (`models/int8/*`) for Video Deepsearch v1.0.

Converts the three v1.0 Hugging Face checkpoints into compact INT8 safetensors (`~7.88 GB` total):
  1. `models/int8/embeddinggemma-2-int8`  (`725.6 MB`, strips unused audio tower)
  2. `models/int8/qwen3-vl-reranker-2b-int8` (`2,716.2 MB`, saves `yes_minus_no.pt`)
  3. `models/int8/kev-4b-int8` (`4,626.2 MB`, folds 248 LoRA layers in fp32, strips unused visual tower)

Run after `python scripts/download_models.py`:
  python scripts/convert_models_int8.py
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
INT8_ROOT = MODELS_DIR / "int8"


def resolve_checkpoint_dir(subdir: str, hf_cache_dir_name: str) -> Path:
    """Find downloaded model either in `models/<subdir>` or standard Hugging Face hub caches."""
    direct = MODELS_DIR / subdir
    if direct.is_dir() and (any(direct.glob("*.safetensors")) or (direct / "head.pt").is_file()):
        return direct

    candidates = [
        MODELS_DIR / ".hf" / "hub" / hf_cache_dir_name / "snapshots",
        Path.home() / ".cache" / "huggingface" / "hub" / hf_cache_dir_name / "snapshots",
    ]
    if "HF_HOME" in os.environ:
        candidates.insert(0, Path(os.environ["HF_HOME"]) / "hub" / hf_cache_dir_name / "snapshots")

    for snap_root in candidates:
        if snap_root.is_dir():
            snaps = sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for s in snaps:
                if s.is_dir():
                    return s
    raise FileNotFoundError(
        f"Could not find {hf_cache_dir_name} in {direct} or HF cache. Run `python scripts/download_models.py` first."
    )


def quantize_2d_per_row(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization (`w_q` [N, K] int8, `w_scale` [N] float32)."""
    w_max = w_fp32.abs().amax(dim=-1).clamp_min(1e-8)
    w_scale = (w_max / 127.0).to(torch.float32).cpu().contiguous()
    w_q = (w_fp32 / w_scale.to(w_fp32.device).unsqueeze(1)).round().clamp(-127, 127).to(torch.int8).cpu().contiguous()
    return w_q, w_scale


def is_eligible_2d_linear(shape: list[int] | tuple[int, ...]) -> bool:
    return (
        len(shape) == 2
        and shape[0] >= 256
        and shape[1] >= 256
        and (shape[0] % 16 == 0)
        and (shape[1] % 16 == 0)
    )


def copy_metadata_files(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name.endswith(".safetensors.index.json"):
            continue
        target = dst_dir / item.name
        if item.is_dir():
            if not target.exists():
                shutil.copytree(item, target)
        elif item.is_file():
            shutil.copy2(item, target)


def convert_embeddinggemma(quant_device: str) -> dict:
    dst = INT8_ROOT / "embeddinggemma-2-int8"
    manifest_f = dst / "int8_manifest.json"
    if manifest_f.is_file():
        print("[1/3] embeddinggemma-2-int8 already exists, skipping.")
        return json.loads(manifest_f.read_text("utf-8"))

    t0 = time.perf_counter()
    snap = resolve_checkpoint_dir("v1-fp16/embeddinggemma-2", "models--google--embeddinggemma-2")
    print(f"[1/3] Converting EmbeddingGemma-2 from {snap} -> {dst}...", flush=True)
    copy_metadata_files(snap, dst)

    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text("utf-8"))
    cfg["audio_config"] = None
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    out_tensors: dict[str, torch.Tensor] = {}
    quantized_modules: list[str] = []
    skipped_audio = 0

    for src_sf in sorted(snap.glob("*.safetensors")):
        with safe_open(str(src_sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("audio_tower.") or key.startswith("embed_audio."):
                    skipped_audio += 1
                    continue
                t = f.get_tensor(key)
                is_lm_proj = (
                    key.startswith("language_model.layers.")
                    and key.endswith(".weight")
                    and (".mlp." in key or ".self_attn." in key)
                    and not key.endswith("_norm.weight")
                    and is_eligible_2d_linear(t.shape)
                )
                if is_lm_proj:
                    mod_prefix = key[: -len(".weight")]
                    wq, ws = quantize_2d_per_row(t.to(quant_device, dtype=torch.float32))
                    out_tensors[f"{mod_prefix}.w_q"] = wq
                    out_tensors[f"{mod_prefix}.w_scale"] = ws
                    quantized_modules.append(mod_prefix)
                else:
                    out_tensors[key] = t.to(torch.bfloat16) if t.is_floating_point() else t

    shard_name = "model_int8.safetensors"
    save_file(out_tensors, str(dst / shard_name))
    sz_mb = round((dst / shard_name).stat().st_size / (1024**2), 1)
    out_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manifest = {
        "model": "google/embeddinggemma-2",
        "shards": [shard_name],
        "quantized_modules": sorted(quantized_modules),
        "skipped_audio_tensors": skipped_audio,
        "disk_mb": sz_mb,
        "convert_seconds": round(time.perf_counter() - t0, 2),
    }
    manifest_f.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  Done EmbeddingGemma-2 INT8: {sz_mb} MB ({len(quantized_modules)} INT8 modules)", flush=True)
    return manifest


def convert_qwen_vl_reranker(quant_device: str) -> dict:
    dst = INT8_ROOT / "qwen3-vl-reranker-2b-int8"
    manifest_f = dst / "int8_manifest.json"
    if manifest_f.is_file():
        print("[2/3] qwen3-vl-reranker-2b-int8 already exists, skipping.")
        return json.loads(manifest_f.read_text("utf-8"))

    t0 = time.perf_counter()
    snap = resolve_checkpoint_dir("v1-fp16/qwen3-vl-reranker-2b", "models--Qwen--Qwen3-VL-Reranker-2B")
    print(f"[2/3] Converting Qwen3-VL-Reranker-2B from {snap} -> {dst}...", flush=True)
    copy_metadata_files(snap, dst)

    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=False, local_files_only=True)
    vocab = tok.get_vocab()
    yes_id, no_id = int(vocab["yes"]), int(vocab["no"])

    out_tensors: dict[str, torch.Tensor] = {}
    quantized_modules: list[str] = []
    yes_minus_no = None

    for sf_path in sorted(snap.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if key in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
                    if yes_minus_no is None or key == "lm_head.weight":
                        yes_minus_no = (t[yes_id].to(torch.float32) - t[no_id].to(torch.float32)).to(torch.bfloat16).contiguous()
                    if key == "lm_head.weight":
                        continue

                clean_key = key.removeprefix("model.")
                is_lm_proj = (
                    clean_key.startswith("language_model.layers.")
                    and clean_key.endswith(".weight")
                    and (".mlp." in clean_key or ".self_attn." in clean_key)
                    and not clean_key.endswith("_norm.weight")
                    and is_eligible_2d_linear(t.shape)
                )
                if is_lm_proj:
                    mod_prefix = clean_key[: -len(".weight")]
                    wq, ws = quantize_2d_per_row(t.to(quant_device, dtype=torch.float32))
                    out_tensors[f"{mod_prefix}.w_q"] = wq
                    out_tensors[f"{mod_prefix}.w_scale"] = ws
                    quantized_modules.append(mod_prefix)
                else:
                    out_tensors[clean_key] = t.to(torch.bfloat16) if t.is_floating_point() else t

    if yes_minus_no is None:
        raise RuntimeError("Failed to extract yes_minus_no readout vector from Qwen3-VL-Reranker-2B")
    torch.save(yes_minus_no, dst / "yes_minus_no.pt")

    shard_name = "model_int8.safetensors"
    save_file(out_tensors, str(dst / shard_name))
    sz_mb = round((dst / shard_name).stat().st_size / (1024**2), 1)
    out_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manifest = {
        "model": "Qwen/Qwen3-VL-Reranker-2B",
        "shards": [shard_name],
        "quantized_modules": sorted(quantized_modules),
        "disk_mb": sz_mb,
        "convert_seconds": round(time.perf_counter() - t0, 2),
    }
    manifest_f.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  Done Qwen3-VL-Reranker-2B INT8: {sz_mb} MB ({len(quantized_modules)} INT8 modules)", flush=True)
    return manifest


def convert_kev_4b(quant_device: str) -> dict:
    dst = INT8_ROOT / "kev-4b-int8"
    manifest_f = dst / "int8_manifest.json"
    if manifest_f.is_file():
        print("[3/3] kev-4b-int8 already exists, skipping.")
        return json.loads(manifest_f.read_text("utf-8"))

    t0 = time.perf_counter()
    kev_snap = resolve_checkpoint_dir("v1-fp16/kev-4b", "models--jaredpalmer--kev-4b")
    acfg = json.loads((kev_snap / "adapter_config.json").read_text("utf-8"))
    head_meta = torch.load(kev_snap / "head.pt", map_location="cpu")
    base_repo = str(head_meta.get("base") or acfg.get("base_model_name_or_path") or "Qwen/Qwen3.5-4B-Base")
    base_snap = resolve_checkpoint_dir("v1-fp16/qwen3.5-4b-base", "models--" + base_repo.replace("/", "--"))
    lora_scale = float(acfg["lora_alpha"]) / float(acfg["r"])

    print(f"[3/3] Converting Kev-4B (merging LoRA scale={lora_scale} + quantizing LM) -> {dst}...", flush=True)
    copy_metadata_files(base_snap, dst)
    shutil.copy2(kev_snap / "head.pt", dst / "head.pt")

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    with safe_open(str(kev_snap / "adapter_model.safetensors"), framework="pt", device="cpu") as fa:
        for akey in fa.keys():
            if akey.endswith(".lora_A.weight"):
                mp = akey.removeprefix("base_model.model.")[: -len(".lora_A.weight")]
                lora_a[mp] = fa.get_tensor(akey)
            elif akey.endswith(".lora_B.weight"):
                mp = akey.removeprefix("base_model.model.")[: -len(".lora_B.weight")]
                lora_b[mp] = fa.get_tensor(akey)

    out_tensors: dict[str, torch.Tensor] = {}
    quantized_modules: list[str] = []
    merged_lora_count = 0

    for sf_path in sorted(base_snap.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("model.language_model."):
                    continue
                clean_key = key.removeprefix("model.language_model.")
                t = f.get_tensor(key)
                mod_prefix = clean_key[: -len(".weight")] if clean_key.endswith(".weight") else ""

                if mod_prefix in lora_a:
                    w_acc = t.to(quant_device, dtype=torch.float32)
                    la = lora_a[mod_prefix].to(quant_device, dtype=torch.float32)
                    lb = lora_b[mod_prefix].to(quant_device, dtype=torch.float32)
                    w_acc = w_acc + (lb @ la) * lora_scale
                    merged_lora_count += 1
                else:
                    w_acc = None

                is_lm_proj = (
                    clean_key.startswith("layers.")
                    and clean_key.endswith(".weight")
                    and (".mlp." in clean_key or ".self_attn." in clean_key or ".linear_attn." in clean_key)
                    and "norm" not in clean_key
                    and "conv1d" not in clean_key
                    and is_eligible_2d_linear(t.shape)
                )
                if is_lm_proj:
                    src_fp32 = w_acc if w_acc is not None else t.to(quant_device, dtype=torch.float32)
                    wq, ws = quantize_2d_per_row(src_fp32)
                    out_tensors[f"{mod_prefix}.w_q"] = wq
                    out_tensors[f"{mod_prefix}.w_scale"] = ws
                    quantized_modules.append(mod_prefix)
                else:
                    if w_acc is not None:
                        out_tensors[clean_key] = w_acc.to(torch.bfloat16).cpu().contiguous()
                    else:
                        out_tensors[clean_key] = t.to(torch.bfloat16) if t.is_floating_point() else t
                del w_acc

    if merged_lora_count != len(lora_a):
        raise RuntimeError(f"Merged {merged_lora_count} LoRA modules vs {len(lora_a)} expected")
    lora_a.clear()
    lora_b.clear()

    shard_name = "model_int8.safetensors"
    save_file(out_tensors, str(dst / shard_name))
    sz_mb = round((dst / shard_name).stat().st_size / (1024**2), 1)
    out_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manifest = {
        "model": f"jaredpalmer/kev-4b (merged {base_repo} text + LoRA)",
        "shards": [shard_name],
        "quantized_modules": sorted(quantized_modules),
        "merged_lora_modules": merged_lora_count,
        "head_dim": int(head_meta.get("head_dim", 256)),
        "temperature": float(head_meta.get("temperature", 1.0)),
        "option_isolation": bool(head_meta.get("option_isolation", False)),
        "disk_mb": sz_mb,
        "convert_seconds": round(time.perf_counter() - t0, 2),
    }
    manifest_f.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  Done Kev-4B INT8: {sz_mb} MB ({len(quantized_modules)} INT8 modules, {merged_lora_count} LoRA folded)", flush=True)
    return manifest


def main() -> None:
    quant_device = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = convert_embeddinggemma(quant_device)
    m2 = convert_qwen_vl_reranker(quant_device)
    m3 = convert_kev_4b(quant_device)
    print(json.dumps({"gemma_mb": m1["disk_mb"], "qwen_vl_reranker_mb": m2["disk_mb"], "kev_4b_mb": m3["disk_mb"]}, indent=2))


if __name__ == "__main__":
    main()
