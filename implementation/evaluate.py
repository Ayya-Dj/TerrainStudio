from collections import Counter, defaultdict
from datetime import datetime
import json
import sys

import numpy as np
import torch

from model import Generator, load_pipeline, to_model
from terrain import (BASE_MODELS, CATEGORIES, CEILING, DATA, EVALUATIONS, FLOOR, MANIFEST, classify, decode, digest,
                     encode, measure, read_manifest, read_png, settings, write_json)

USAGE = ("Use: Start.bat evaluate   or   Start.bat evaluate --run <run> --epoch <n>\n"
         "Either one can end with other seeds for that comparison: --evaluation_seeds <seed> <seed> ...")


def evaluation_plan(rows, count):
    """Rotate through terrain types using captions shared by the training and test sets."""
    trained = {r["caption"] for r in rows if r["split"] == "train"}
    by_type = defaultdict(list)
    for caption in sorted({r["caption"] for r in rows if r["split"] == "test" and r["caption"] in trained}):
        by_type[caption.split(", ")[0]].append(caption)
    plan = []
    while len(plan) < count and any(by_type.values()):
        for category in CATEGORIES:
            if by_type[category] and len(plan) < count:
                plan.append(by_type[category].pop(0))
    return plan


def evaluate(args):
    cfg = settings()
    lora = cfg["lora"]
    steps = cfg["steps"]
    guidance = cfg["guidance"]
    prompt_count = cfg["evaluation_prompts"]
    seeds = cfg["evaluation_seeds"]
    if "--evaluation_seeds" in args:   # Seeds consume all remaining arguments.
        at = args.index("--evaluation_seeds")
        args, typed = args[:at], args[at + 1:]
        if not typed or not all(word.isdigit() for word in typed):
            raise SystemExit(USAGE)
        seeds = [int(word) for word in typed]
    if args:
        if len(args) != 4 or args[0] != "--run" or args[2] != "--epoch" or not args[3].isdigit():
            raise SystemExit(USAGE)
        lora = dict(run=args[1], epoch=int(args[3]))
    gen = Generator(lora)
    rows = gen.rows
    modes = ("Baseline", "LoRA") if lora else ("Baseline",)
    title = f"Base model: {BASE_MODELS[gen.base]['title']}." + (
        f" LoRA: run {lora['run']}, epoch {lora['epoch']}." if lora else " No LoRA, so only the baseline runs.")
    print(title, flush=True)
    prompts = evaluation_plan(rows, prompt_count)
    folder = EVALUATIONS / f"comparison-{datetime.now():%Y%m%d-%H%M%S}"
    write_json(folder / "plan.json", dict(prompts=prompts, seeds=seeds, steps=steps, guidance=guidance,
                                          manifest_sha256=digest(MANIFEST), base_model=gen.base, lora=lora))
    results = []
    for mode in modes:
        for prompt in prompts:
            reference = [r for r in rows if r["split"] == "test" and r["caption"] == prompt]
            for seed in seeds:
                record = dict(mode=mode, prompt=prompt, seed=seed)
                try:
                    out, _, info = gen.run(prompt, mode, seed, steps, guidance,
                                           folder / mode / f"{len(results):03}")
                    record.update(output=str(out.relative_to(folder)), status=info["status"],
                                  failures=info["failures"], measured_category=info["measured_category"],
                                  category_match=info["category_match"], attribute_match=info["attribute_match"],
                                  inference_s=info["inference_s"], processing_s=info["processing_s"])
                    # Compare against the median for the same test description.
                    for key in ("elevation_quantiles_m", "slope_quantiles_deg"):
                        ref = np.median([r[key] for r in reference], axis=0)
                        record[key + "_error"] = float(np.abs(np.asarray(info["measurements"][key]) - ref).mean())
                    ref = float(np.median([r["roughness_m"] for r in reference]))
                    record["roughness_error_m"] = abs(info["measurements"]["roughness_m"] - ref)
                except Exception as exc:
                    record.update(status="failed", error=str(exc))
                results.append(record)
                print(f"{mode:8} {len(results):3}/{len(modes) * len(prompts) * len(seeds)} {record['status']:7} {prompt}",
                      flush=True)
    with (folder / "results.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)

    def mean(group, key):
        values = [r[key] for r in group if r.get(key) is not None]
        return float(np.mean(values)) if values else None

    keys = ["valid", "category_match", "attribute_match", "elevation_quantiles_m_error", "slope_quantiles_deg_error",
            "roughness_error_m", "inference_s", "processing_s"]
    summary = {}
    for mode in modes:
        group = [r for r in results if r["mode"] == mode]
        summary[mode] = dict(attempts=len(group), valid=sum(r["status"] == "ok" for r in group) / len(group),
                             **{k: mean(group, k) for k in keys[1:]},
                             category_match_by_type={c: mean([r for r in group if r["prompt"].startswith(c + ",")],
                                                             "category_match") for c in CATEGORIES})
    lines = ["| | " + " | ".join(modes) + " |", "|---|" + "---:|" * len(modes)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join("-" if summary[m][k] is None else f"{summary[m][k]:.3f}" for m in modes)
                     + " |")
    write_json(folder / "summary.json", summary)
    (folder / "summary.md").write_text(f"{title}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join([title, "", *lines]), f"\nSaved to {folder}", flush=True)


def vae_check():
    """Compare VAE reconstruction errors for global and per-tile scaling."""
    base = settings()["base_model"]
    rows = read_manifest()
    picked, per = [], Counter()
    for r in rows:
        if r["split"] == "validation" and per[r["category"]] < 3:
            picked.append(r)
            per[r["category"]] += 1
    vae = load_pipeline(base, training=True).vae
    print(f"VAE of {BASE_MODELS[base]['title']}", flush=True)
    results = []
    for representation in ("absolute", "relative"):
        for r in picked:
            values = read_png(DATA / r["file"])
            z0 = decode(values)
            x = values.astype(np.float32) / 32767.5 - 1 if representation == "absolute" else to_model(values)
            x = torch.from_numpy(x).to("cuda")[None, None].expand(1, 3, -1, -1)
            with torch.inference_mode():
                y = vae.decode(vae.encode(x).latent_dist.mode()).sample[0].mean(0)
            unit = ((y.float() + 1) / 2).clamp(0, 1).cpu().numpy()
            if representation == "absolute":
                z1 = decode(encode(FLOOR + unit * (CEILING - FLOOR)))
            else:
                z1 = z0.min() + unit * (z0.max() - z0.min())
            m1 = measure(z1)
            err = z1 - z0
            results.append(dict(representation=representation, sample=r["id"], category=r["category"],
                                relief_m=r["relief_m"], mae_m=float(np.abs(err).mean()),
                                rmse_m=float(np.sqrt((err ** 2).mean())),
                                mae_relative_to_relief=float(np.abs(err).mean() / max(r["relief_m"], 1)),
                                category_kept=classify(m1) == r["category"],
                                slope_error_deg=m1["mean_slope_deg"] - r["mean_slope_deg"]))
            print(f"{representation:8} {r['category']:9} average error {results[-1]['mae_m']:7.1f} m", flush=True)
    summary = {}
    for rep in ("absolute", "relative"):
        group = [x for x in results if x["representation"] == rep]
        summary[rep] = dict(samples=len(group), mean_mae_m=float(np.mean([x["mae_m"] for x in group])),
                            mean_mae_relative_to_relief=float(np.mean([x["mae_relative_to_relief"] for x in group])),
                            category_kept=sum(x["category_kept"] for x in group))
    folder = EVALUATIONS / f"vae-check-{datetime.now():%Y%m%d-%H%M%S}"
    write_json(folder / "report.json", dict(manifest_sha256=digest(MANIFEST), base_model=base, summary=summary,
                                            samples=results))
    print(json.dumps(summary, indent=2), f"\nSaved to {folder}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["vae-check"]:
        vae_check()
    else:
        evaluate(sys.argv[2:])
