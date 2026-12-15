from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import csv
import json
import math
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict

from model import load_pipeline, system_info, to_model
from terrain import DATA, MANIFEST, RUNS, digest, read_json, read_manifest, read_png, settings, write_json

LAYERS = ["to_q", "to_k", "to_v", "to_out.0"]
VALIDATION_BATCH = 8                             # Fixed across runs for comparable validation losses.
RESUME = "resume.pt"
OPTIONS = {"--base_model": str, "--rank": int, "--epochs": int, "--patience": int, "--batch_size": int,
           "--learning_rate": float, "--augment": json.loads, "--training_seed": int}
USAGE = ("Use: Start.bat train\n"
         "     Start.bat train --resume <run>\n"
         "     Start.bat train --rank 32 --learning_rate 0.0003   (one or more of: " + ", ".join(OPTIONS) + ")")


def load_split(rows):
    def read(row):
        return torch.from_numpy(np.ascontiguousarray(to_model(read_png(DATA / row["file"])), dtype=np.float32))

    with ThreadPoolExecutor() as pool:
        return torch.stack(list(pool.map(read, rows))), [row["caption"] for row in rows]


def batches(images, captions, size, shuffle=None, augment=False):
    """Yield three-channel GPU batches with captions in matching order."""
    order = torch.randperm(len(images), generator=shuffle) if shuffle else torch.arange(len(images))
    for start in range(0, len(order), size):
        index = order[start:start + size]
        x = images[index].to("cuda")
        if augment:
            turns = torch.randint(4, (len(index),), generator=shuffle).tolist()
            mirror = (torch.rand(len(index), generator=shuffle) < 0.5).tolist()
            x = torch.stack([torch.rot90(v, k).flip(1) if m else torch.rot90(v, k) for v, k, m in zip(x, turns, mirror)])
        yield x.unsqueeze(1).expand(-1, 3, -1, -1), [captions[i] for i in index.tolist()]


def denoising_loss(pipe, scheduler, pixels, text, rng):
    with torch.no_grad():
        latents = pipe.vae.encode(pixels).latent_dist.sample(generator=rng)
        latents = (latents * pipe.vae.config.scaling_factor).half()
        noise = torch.randn(latents.shape, device="cuda", dtype=latents.dtype, generator=rng)
        steps = torch.randint(scheduler.config.num_train_timesteps, (len(pixels),), device="cuda", generator=rng)
        noisy = scheduler.add_noise(latents, noise, steps)
        target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(latents, noise, steps)
    with torch.autocast("cuda", dtype=torch.float16):
        predicted = pipe.unet(noisy, steps, text).sample
    return F.mse_loss(predicted.float(), target.float())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)


def save_state(run, epoch, params, optimizer, scaler, order, rng):
    """Save both RNG states to preserve sample order and noise on resume."""
    state = dict(epoch=epoch, weights=[p.detach().cpu() for p in params], optimizer=optimizer.state_dict(),
                 scaler=scaler.state_dict(), order=order.get_state(), noise=rng.get_state())
    part = run / (RESUME + ".part")
    torch.save(state, part)
    part.replace(run / RESUME)   # Atomic replacement prevents partial checkpoints.


def train(resume=None, changes=None):
    cfg = settings()
    cfg.update(changes or {})
    if resume:
        run = RUNS / resume
        log = read_json(run / "training.json") if (run / "training.json").is_file() else None
        if log is None or not (run / RESUME).is_file():
            raise SystemExit(f"Run '{resume}' cannot be continued: it has no {RESUME} "
                             "(it has finished, or it never completed an epoch).")
        if log["manifest_sha256"] != digest(MANIFEST):
            raise SystemExit(f"Run {resume} was started on a different dataset than the current data\\manifest.jsonl.")
        cfg = log["settings"]
    base_model = cfg["base_model"]
    rank = cfg["rank"]
    epochs = cfg["epochs"]
    patience = cfg.get("patience", 0)   # Zero disables early stopping.
    batch = cfg["batch_size"]
    learning_rate = cfg["learning_rate"]
    augment = cfg["augment"]
    seed = cfg["training_seed"]
    rows = read_manifest()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    pipe = load_pipeline(base_model, training=True)
    pipe.unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=LAYERS, init_lora_weights="gaussian"))
    params = [p for p in pipe.unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(params, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    data = {split: load_split([r for r in rows if r["split"] == split]) for split in ("train", "validation")}
    distinct = sorted({c for _, captions in data.values() for c in captions})
    with torch.no_grad():
        embedding = dict(zip(distinct, pipe.encode_prompt(distinct, "cuda", 1, False)[0]))
    samples, n = len(data["train"][0]), math.ceil(len(data["train"][0]) / batch)
    print(f"Training on {samples} heightmaps, validating on {len(data['validation'][0])}: rank {rank}, "
          f"{epochs} epochs, batch {batch}, learning rate {learning_rate:g}, seed {seed}.", flush=True)

    def validate():
        """Reuse the same noise across validation runs."""
        pipe.unet.eval()
        noise, total = torch.Generator("cuda").manual_seed(seed + 1), 0.0
        with torch.no_grad():
            for pixels, captions in batches(*data["validation"], VALIDATION_BATCH):
                text = torch.stack([embedding[c] for c in captions])
                total += denoising_loss(pipe, scheduler, pixels, text, noise).item() * len(captions)
        return total / len(data["validation"][0])

    if not resume:
        run = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
        run.mkdir(parents=True)
        log = dict(settings=cfg, manifest_sha256=digest(MANIFEST), trainable_parameters=sum(p.numel() for p in params),
                   system=system_info(), validation_loss_before_training=validate(), epochs=[])
        write_json(run / "training.json", log)
        print(f"Validation loss before training (the untuned model): {log['validation_loss_before_training']:.5f}",
              flush=True)
        steps = (run / "steps.csv").open("w", encoding="utf-8")
        steps.write("epoch,batch,loss\n")

    order = torch.Generator().manual_seed(seed)        # Sample order and augmentation
    rng = torch.Generator("cuda").manual_seed(seed)    # Diffusion noise
    done = 0
    if resume:
        state = torch.load(run / RESUME, map_location="cpu", weights_only=True)
        done = state["epoch"]
        if done > len(log["epochs"]):
            raise SystemExit(f"Run {resume}: training.json records fewer epochs than {RESUME}. It cannot be continued.")
        for p, saved in zip(params, state["weights"]):
            p.data.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        order.set_state(state["order"])
        rng.set_state(state["noise"])
        log["epochs"] = log["epochs"][:done]                      # Discard log entries newer than the checkpoint.
        log.setdefault("resumed_after_epochs", []).append(done)
        kept = [line for line in (run / "steps.csv").read_text(encoding="utf-8").splitlines()[1:]
                if int(line.split(",")[0]) <= done]
        steps = (run / "steps.csv").open("w", encoding="utf-8")
        steps.write("epoch,batch,loss\n" + "".join(line + "\n" for line in kept))
        print(f"Continuing run {resume} after epoch {done} of {epochs}.", flush=True)

    torch.cuda.reset_peak_memory_stats()
    for epoch in range(done + 1, epochs + 1):
        start, total, count = time.perf_counter(), 0.0, 0
        pipe.unet.train()
        for i, (pixels, captions) in enumerate(batches(*data["train"], batch, order, augment), 1):
            loss = denoising_loss(pipe, scheduler, pixels, torch.stack([embedding[c] for c in captions]), rng)
            if not torch.isfinite(loss):
                raise SystemExit(f"Training loss became infinite or undefined at epoch {epoch}, batch {i}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            value = loss.item()
            total += value * len(captions)
            count += len(captions)
            steps.write(f"{epoch},{i},{value:.6f}\n")
            if i % max(1, n // 10) == 0:
                rate = count / (time.perf_counter() - start)
                left = ((epochs - epoch + 1) * samples - count) / rate
                print(f"epoch {epoch}/{epochs}  {100 * i // n:3}%  loss {total / count:.4f}  "
                      f"about {max(1, round(left / 60))} min left", flush=True)
        seconds = time.perf_counter() - start
        val_loss = validate()
        weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(pipe.unet))
        type(pipe).save_lora_weights(run / f"epoch-{epoch:03}", unet_lora_layers=weights, safe_serialization=True)
        log["epochs"].append(dict(epoch=epoch, training_loss=total / count, validation_loss=val_loss,
                                  epoch_seconds=seconds, heightmaps_per_second=count / seconds,
                                  peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30))
        write_json(run / "training.json", log)
        write_csv(run / "epochs.csv", [dict(epoch=0, validation_loss=log["validation_loss_before_training"]),
                                       *log["epochs"]])
        steps.flush()
        save_state(run, epoch, params, optimizer, scaler, order, rng)
        print(f"epoch {epoch}: training loss {total / count:.5f}, validation loss {val_loss:.5f}, "
              f"{seconds / 60:.1f} min", flush=True)
        losses = [e["validation_loss"] for e in log["epochs"]]
        if patience and len(losses) - 1 - losses.index(min(losses)) >= patience:
            print(f"Stopping early: the last {patience} epochs gave no new lowest validation loss.", flush=True)
            break
    steps.close()
    (run / RESUME).unlink(missing_ok=True)
    print(f"Saved every epoch in {run}. Compare them with 'Start.bat evaluate --run {run.name} --epoch <n>', "
          'then put the best one under "lora" in settings.json.', flush=True)


if __name__ == "__main__":
    words = sys.argv[2:]
    resume, changes = None, {}
    try:
        if len(words) == 2 and words[0] == "--resume":
            resume = words[1]
        else:
            changes = {name[2:]: OPTIONS[name](text) for name, text in zip(words[0::2], words[1::2], strict=True)}
    except (KeyError, ValueError):
        raise SystemExit(USAGE) from None
    try:
        train(resume, changes)
    except torch.OutOfMemoryError:
        raise SystemExit("The graphics card ran out of memory. Lower batch_size in settings.json.") from None
