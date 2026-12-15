import csv
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMPL = HERE.parent / "implementation"
RUNS = IMPL / "training"
EVALUATIONS = IMPL / "evaluations"
EPOCHS, PATIENCE, SEED = 30, 3, 1080915
TYPES = ("mountains", "valleys", "hills", "canyons", "plateaus", "ridges", "plains")
MODEL_TITLES = {"sd15": "Stable Diffusion 1.5", "sd21": "Stable Diffusion 2.1 base"}

FIRST_SEEDS = [31, 47, 73]
RECHECK_SEEDS = [1082422027, 3084023458, 3382445191, 1025000869, 1381793468]
RECHECK = [("20261202-145243", 20),   # SD 1.5, rank 32
           ("20261202-170547", 20)]   # SD 2.1, rank 16


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def experiments():
    found = []
    for folder in sorted(RUNS.iterdir()):
        if (folder / "training.json").is_file():
            record = read_json(folder / "training.json")
            if (record["settings"]["epochs"], record["settings"]["training_seed"]) == (EPOCHS, SEED):
                found.append((folder.name, record))
    return found


def outcome(record):
    losses = [e["validation_loss"] for e in record["epochs"]]
    if len(losses) == EPOCHS:
        return "finished"
    if losses and len(losses) - 1 - losses.index(min(losses)) >= PATIENCE:
        return "stopped early"
    return "failed"


def compare():
    """Run missing comparisons for the configured base model."""
    base = read_json(IMPL / "settings.json")["base_model"]
    done = set()
    for folder in EVALUATIONS.glob("comparison-*"):
        plan = read_json(folder / "plan.json")
        lora = plan.get("lora")
        if lora and plan.get("seeds") == FIRST_SEEDS and (folder / "summary.json").is_file():
            done.add((lora["run"], lora["epoch"]))
    todo, left = [], 0   # left counts comparisons for the other base model.
    for run, record in experiments():
        if outcome(record) != "failed":
            last = len(record["epochs"])
            for epoch in sorted({*range(5, last + 1, 5), last}):
                if (run, epoch) not in done:
                    if record["settings"]["base_model"] == base:
                        todo.append((run, epoch))
                    else:
                        left += 1
    print(f"{len(todo)} comparisons to make (about 4.5 minutes each).", flush=True)
    for number, (run, epoch) in enumerate(todo, 1):
        print(f"Comparison {number} of {len(todo)}: run {run}, epoch {epoch}", flush=True)
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(IMPL / "bootstrap.ps1"), "evaluate", "--run", run, "--epoch", str(epoch)], cwd=IMPL)
    if left:
        print(f'{left} more comparisons are of experiments trained on the other base model. Change "base_model" in '
              f"{IMPL / 'settings.json'}, start this file again, and change it back afterwards.", flush=True)


def counts(results, mode):
    group = [r for r in results if r["mode"] == mode]
    measured = [r for r in group if "category_match" in r]

    def mean(key):
        values = [r[key] for r in measured if r.get(key) is not None]
        return round(statistics.mean(values), 3) if values else ""

    by_type = {t: sum(bool(r["category_match"]) for r in measured if r["prompt"].startswith(t + ",")) for t in TYPES}
    return dict(attempts=len(group),
                valid=sum(r.get("status") == "ok" for r in group),
                type_matched=sum(bool(r["category_match"]) for r in measured),
                all_five_terms=sum(bool(r["category_match"]) and r.get("attribute_match") == 1.0 for r in measured),
                attribute_terms=sum(round((r.get("attribute_match") or 0) * 4) for r in measured),
                slope_error_deg=mean("slope_quantiles_deg_error"), roughness_error_m=mean("roughness_error_m"),
                elevation_error_m=mean("elevation_quantiles_m_error"), generation_s=mean("inference_s"), **by_type)


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(key, "")) for key in columns.values()) + " |" for r in rows]
    return "\n".join(lines)


def tables():
    training = []
    for run, record in experiments():
        used = record["settings"]
        epochs = record["epochs"]
        losses = [e["validation_loss"] for e in epochs]
        line = dict(model=used["base_model"], rank=used["rank"], learning_rate=used["learning_rate"],
                    seed=used["training_seed"], epochs_planned=used["epochs"], epochs_completed=len(epochs),
                    outcome=outcome(record), run=run, trainable_parameters=record["trainable_parameters"],
                    validation_loss_untuned=round(record["validation_loss_before_training"], 5),
                    lowest_validation_loss=round(min(losses), 5) if losses else "",
                    lowest_at_epoch=losses.index(min(losses)) + 1 if losses else "")
        for e in (5, 10, 15, 20, 25, 30):
            line[f"validation_loss_epoch_{e}"] = round(losses[e - 1], 5) if len(losses) >= e else ""
        line["training_minutes"] = round(sum(e["epoch_seconds"] for e in epochs) / 60, 1) if epochs else ""
        line["peak_vram_gb"] = round(max(e["peak_vram_gb"] for e in epochs), 2) if epochs else ""
        training.append(line)
    training.sort(key=lambda r: (r["model"], r["rank"], r["learning_rate"], r["seed"], r["run"]))
    write_csv(HERE / "training-summary.csv", training)

    loras, baselines = [], {}
    first, second = {}, {}
    for folder in sorted(EVALUATIONS.glob("comparison-*")):
        plan = read_json(folder / "plan.json")
        lora = plan.get("lora")
        if not isinstance(lora, dict) or not (folder / "results.jsonl").is_file():
            continue
        if not (RUNS / lora["run"] / "training.json").is_file():
            continue
        record = read_json(RUNS / lora["run"] / "training.json")
        used = record["settings"]
        model = used.get("base_model", "sd15")   # Older runs default to SD 1.5.
        attempts = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
        results = [json.loads(line) for line in attempts if line]
        key = (lora["run"], lora["epoch"])
        if plan.get("seeds") == RECHECK_SEEDS:
            second[key] = (results, folder.name, model, used)
            continue
        if plan.get("seeds") != FIRST_SEEDS:
            continue
        if key in RECHECK:
            first[key] = (results, folder.name)
        losses = [e["validation_loss"] for e in record["epochs"]]
        loras.append(dict(model=model, rank=used["rank"], learning_rate=used["learning_rate"],
                          seed=used["training_seed"], epoch=lora["epoch"],
                          validation_loss=round(losses[lora["epoch"] - 1], 5) if len(losses) >= lora["epoch"] else "",
                          **counts(results, "LoRA"), run=lora["run"], comparison=folder.name))
        baselines.setdefault(model, []).append(dict(model=model, **counts(results, "Baseline"), comparison=folder.name))
    loras.sort(key=lambda r: (r["model"], r["rank"], r["learning_rate"], r["seed"], r["epoch"], r["comparison"]))
    quality = ("valid", "type_matched", "all_five_terms", "attribute_terms", *TYPES)
    baseline_rows, notes = [], []
    for model, rows in sorted(baselines.items()):
        baseline_rows.append(dict(rows[0], rank="", learning_rate="", seed="", epoch="baseline", validation_loss="",
                                  run=""))
        if any(tuple(r[k] for k in quality) != tuple(rows[0][k] for k in quality) for r in rows):
            notes.append(f"The baseline of {MODEL_TITLES.get(model, model)} did not give the same counts "
                         "in every comparison.")
    write_csv(HERE / "evaluation-summary.csv", [dict(r, kind="LoRA") for r in loras]
              + [dict({k: b.get(k, "") for k in loras[0]}, kind="baseline") for b in baseline_rows] if loras else [])

    shown = {"Model": "model", "Rank": "rank", "Learning rate": "learning_rate", "Seed": "seed", "Epoch": "epoch",
             "Validation loss": "validation_loss", "Valid (of 72)": "valid", "Type matched": "type_matched",
             "All five terms": "all_five_terms", "Attribute terms (of 288)": "attribute_terms",
             "Slope error (°)": "slope_error_deg", "Roughness error (m)": "roughness_error_m",
             "Generation (s)": "generation_s", "Run": "run", "Comparison": "comparison"}
    by_type = {"Model": "model", "Rank": "rank", "Learning rate": "learning_rate", "Seed": "seed", "Epoch": "epoch",
               **{t.capitalize(): t for t in TYPES}}
    best = sorted(loras, key=lambda r: (-r["type_matched"], -r["all_five_terms"], r["slope_error_deg"] or 0))[:10]
    train_shown = {"Model": "model", "Rank": "rank", "Learning rate": "learning_rate", "Seed": "seed",
                   "Epochs planned": "epochs_planned", "Epochs completed": "epochs_completed", "Outcome": "outcome",
                   "Untuned validation loss": "validation_loss_untuned",
                   "Lowest validation loss": "lowest_validation_loss", "At epoch": "lowest_at_epoch",
                   "Minutes": "training_minutes", "Peak VRAM (GB)": "peak_vram_gb", "Run": "run"}
    baseline_shown = {heading: key for heading, key in shown.items()
                      if key not in ("rank", "learning_rate", "seed", "validation_loss", "run")}
    text = ["# Training experiments: results", "",
            "Built by `evaluate_experiments.py` from the records in `implementation\\training` and "
            "`implementation\\evaluations`. Every row names the folder its numbers come from.", "",
            "## Training runs of the experiments", "",
            table(training, train_shown) if training else "None yet.", "",
            "## Untuned baselines", "",
            table(baseline_rows, baseline_shown) if baseline_rows else "None yet.", "",
            *notes, "",
            "## Every compared LoRA", "",
            table(loras, shown) if loras else "None yet.", "",
            "## Terrain type matched, by requested type", "",
            "Attempts per type: mountains 9, valleys 12, hills 12, canyons 12, plateaus 9, ridges 9, plains 9.", "",
            table(baseline_rows + loras, by_type) if loras else "None yet.", "",
            "## The ten with the most terrain types matched", "",
            "Ordered by terrain types matched, then all five terms, then slope error.", "",
            table(best, shown) if best else "None yet.", "",
            *recheck_section(first, second)]
    (HERE / "evaluation-summary.md").write_text("\n".join(text), encoding="utf-8")
    print(f"{len(training)} experiment runs and {len(loras)} compared LoRAs written to:", flush=True)
    for name in ("training-summary.csv", "evaluation-summary.csv", "evaluation-summary.md"):
        print(f"  {HERE / name}", flush=True)


def recheck_section(first, second):
    """Summarise the original, additional and combined seed sets."""
    text = ["## Choosing the final LoRA: the two best, compared again with five more seeds", "",
            f"The two checkpoints that led the comparisons above were generated again from the same "
            f"24 test descriptions, with five generation seeds that had not been used before "
            f"({', '.join(str(s) for s in RECHECK_SEEDS)}) instead of the first three ({', '.join(map(str, FIRST_SEEDS))}). "
            "Each re-check is a new comparison folder; the first comparisons are unchanged. "
            "The untuned baseline was generated again with the same new seeds.", ""]
    if not second:
        return text + ["Not made yet (the top of `evaluate_experiments.py` says how).", ""]

    def row(label, seeds, results, mode, comparison):
        c = counts(results, mode)
        n = c["attempts"]
        pct = lambda k: f"{c[k]} ({100 * c[k] / n:.0f}%)" if n else ""
        return dict(checkpoint=label, seeds=seeds, attempts=n, valid=pct("valid"), type_matched=pct("type_matched"),
                    all_five_terms=pct("all_five_terms"),
                    attribute_terms=f"{c['attribute_terms']} of {4 * n} ({100 * c['attribute_terms'] / (4 * n):.0f}%)",
                    slope_error_deg=c["slope_error_deg"], roughness_error_m=c["roughness_error_m"],
                    comparison=comparison, **{t: c[t] for t in TYPES})

    rows = []
    for key in RECHECK:
        if key not in second:
            continue
        new, new_folder_name, model, used = second[key]
        label = f"{model}, rank {used['rank']}, lr {used['learning_rate']:g}, epoch {key[1]}"
        rows.append(row(f"{model} untuned", "5 new", new, "Baseline", new_folder_name))
        if key in first:
            old, old_folder_name = first[key]
            rows.append(row(label, "first 3", old, "LoRA", old_folder_name))
        rows.append(row(label, "5 new", new, "LoRA", new_folder_name))
        if key in first:
            rows.append(row(label, "all 8", old + new, "LoRA", f"{old_folder_name} + {new_folder_name}"))
    columns = {"Checkpoint": "checkpoint", "Seeds": "seeds", "Attempts": "attempts", "Valid": "valid",
               "Type matched": "type_matched", "All five terms": "all_five_terms",
               "Attribute terms": "attribute_terms", "Slope error (°)": "slope_error_deg",
               "Roughness error (m)": "roughness_error_m", "Comparison": "comparison"}
    by_type = {"Checkpoint": "checkpoint", "Seeds": "seeds", **{t.capitalize(): t for t in TYPES}}
    return text + [table(rows, columns), "", "Terrain type matched, by requested type (4 descriptions of "
                   "valleys, hills and canyons, 3 of each other type; times the number of seeds):", "",
                   table(rows, by_type), ""]


if __name__ == "__main__":
    compare()
    tables()
