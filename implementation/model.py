from datetime import datetime, timezone
from importlib import metadata
import base64
import json
import platform
import sys
import time
import uuid

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from huggingface_hub import snapshot_download

from terrain import (BASE_MODELS, CEILING, CHIP, FLOOR, MANIFEST, OUTPUTS, ROOT, RUNS, SPACING, classify, decode,
                     describe, digest, encode, measure, problems, read_json, read_manifest, save_png, settings,
                     write_json)

MODEL_FILES = ["model_index.json", "scheduler/*", "text_encoder/config.json", "text_encoder/model.safetensors",
               "tokenizer/*", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.safetensors", "feature_extractor/*"]


def base_folder(base):
    return ROOT / "models" / "base" / base


def download_model():
    base = settings()["base_model"]
    model, folder = BASE_MODELS[base], base_folder(base)
    print(f"Downloading {model['title']} from {model['repo']} to {folder}", flush=True)
    snapshot_download(model["repo"], revision=model["revision"], allow_patterns=MODEL_FILES, local_dir=folder)
    print("Done.", flush=True)


def load_pipeline(base, training=False):
    folder = base_folder(base)
    if not (folder / "model_index.json").is_file():
        raise SystemExit(f"{BASE_MODELS[base]['title']} is not in {folder}. Run 'Start.bat download-model' first.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. An NVIDIA GPU with a current driver is required.")
    pipe = StableDiffusionPipeline.from_pretrained(str(folder), torch_dtype=torch.float16, local_files_only=True,
                                                   use_safetensors=True, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.vae.to(dtype=torch.float32)   # Keep the VAE in full precision to preserve height detail.
    pipe.set_progress_bar_config(disable=True)
    if training:
        pipe.to("cuda")
        for module in (pipe.unet, pipe.vae, pipe.text_encoder):
            module.requires_grad_(False).eval()
    else:
        pipe.enable_model_cpu_offload()
    return pipe


def check_lora(lora, base):
    run, epoch = lora["run"], lora["epoch"]
    if not (RUNS / run / "training.json").is_file():
        raise SystemExit(f"There is no training run '{run}' in {RUNS}.")
    log = read_json(RUNS / run / "training.json")
    weights = RUNS / run / f"epoch-{epoch:03}" / "pytorch_lora_weights.safetensors"
    if not weights.is_file():
        raise SystemExit(f"Training run {run} has no saved epoch {epoch}.")
    trained_on = log["settings"].get("base_model", "sd15")   # Older runs default to SD 1.5.
    if trained_on != base:
        raise SystemExit(f'Run {run} was trained on {BASE_MODELS[trained_on]["title"]}. Set "base_model" to '
                         f'"{trained_on}" in settings.json to use it.')
    if log["manifest_sha256"] != digest(MANIFEST):
        raise SystemExit(f"Run {run} was trained on a different dataset than the current data\\manifest.jsonl.")
    return weights


def system_info():
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return dict(os=platform.platform(), python=sys.version.split()[0], cuda=torch.version.cuda,
                gpu=gpu.name if gpu else None, gpu_memory_gb=round(gpu.total_memory / 2**30, 1) if gpu else None,
                packages={p: metadata.version(p) for p in ("torch", "diffusers", "peft", "transformers", "gradio")})


def to_model(values):
    """Scale each heightmap to [-1, 1] using its own elevation range."""
    z = decode(values)
    return (z - z.min()) / max(float(z.max() - z.min()), 1.0) * 2 - 1


def from_model(unit, prompt, rows):
    """Map [0, 1] to metres using the median minimum and relief of matching training tiles."""
    terms = set(prompt.split(", "))
    match = [r for r in rows if r["split"] == "train" and terms <= set(r["caption"].split(", "))]
    match = match or [r for r in rows if r["split"] == "train"]
    base = float(np.median([r["elevation_min_m"] for r in match]))
    span = float(np.median([r["elevation_max_m"] - r["elevation_min_m"] for r in match]))
    return base + unit * span, dict(base_m=base, range_m=span)


def alignment(prompt, m):
    asked = prompt.split(", ")
    got = classify(m)
    measured = describe(got or "unresolved", m).split(", ")[1:]
    attributes = asked[1:]
    hits = sum(t in measured for t in attributes)
    return dict(measured_category=got, category_match=got == asked[0],
                attribute_match=hits / len(attributes) if attributes else None)


def preview_html(values):
    n, size = 256, values.shape[0]
    grid = values.reshape(n, size // n, n, size // n).mean((1, 3))
    spec = dict(n=n, extent=CHIP * SPACING, floor=FLOOR, ceiling=CEILING,
                data=base64.b64encode(np.rint(grid).astype("<u2").tobytes()).decode())
    return (ROOT / "preview.html").read_text(encoding="utf-8").replace("__TERRAIN__", json.dumps(spec))


class Generator:

    def __init__(self, lora):
        """Pass None for a baseline-only generator."""
        self.base, self.lora = settings()["base_model"], lora
        self.rows = read_manifest()
        weights = check_lora(lora, self.base) if lora else None
        self.pipe = load_pipeline(self.base)
        if weights:
            self.pipe.load_lora_weights(str(weights.parent), weight_name=weights.name)

    def run(self, prompt, mode, seed, steps, guidance, folder=None, on_step=None):
        """Return the output folder, 16-bit heightmap and metadata."""
        if mode == "LoRA" and not self.lora:
            raise SystemExit('No LoRA is chosen under "lora" in settings.json, so only the baseline can run.')
        if self.lora and mode == "LoRA":
            self.pipe.enable_lora()
        elif self.lora:
            self.pipe.disable_lora()

        def report(pipe, step, timestep, tensors):
            on_step(min(step + 1, steps), steps)   # Some schedulers add an extra step.
            return tensors

        out = folder or OUTPUTS / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        out.mkdir(parents=True, exist_ok=True)
        info = dict(prompt=prompt, mode=mode, seed=seed, steps=steps, guidance=guidance, resolution=CHIP,
                    representation="relative", base_model=self.base, lora=self.lora if mode == "LoRA" else None,
                    scheduler=type(self.pipe.scheduler).__name__,
                    created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    height_encoding="16-bit PNG, 0 = -500 m, 65535 = 9000 m", pixel_spacing_m=SPACING)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # With CPU offload, inference_mode breaks the next enable_lora() call.
        with torch.no_grad():
            latents = self.pipe(prompt, num_inference_steps=steps, guidance_scale=guidance, height=CHIP, width=CHIP,
                                generator=torch.Generator("cpu").manual_seed(seed), output_type="latent",
                                callback_on_step_end=report if on_step else None).images
            image = self.pipe.vae.decode(latents.float() / self.pipe.vae.config.scaling_factor).sample[0]
            self.pipe.maybe_free_model_hooks()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        unit = ((image.float().mean(0) + 1) / 2).clamp(0, 1).cpu().numpy()
        z, scale = from_model(unit, prompt, self.rows)
        values = encode(z)
        save_png(out / "heightmap.png", values)
        m = measure(decode(values))
        failures = problems(m)
        (out / "preview.html").write_text(preview_html(values), encoding="utf-8")
        info.update(height_scale=scale, status="invalid" if failures else "ok", failures=failures,
                    **alignment(prompt, m), measurements=m, inference_s=t1 - t0,
                    processing_s=time.perf_counter() - t1, system=system_info())
        write_json(out / "metadata.json", info)
        return out, values, info


if __name__ == "__main__":
    download_model()
