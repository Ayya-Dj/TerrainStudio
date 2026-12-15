from pathlib import Path
import asyncio
import csv
import sys
import threading
import webbrowser

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from terrain import OUTPUTS, read_json, write_json

STEPS = 10
GUIDANCE = 7
PORT = 7870
FOLDER = HERE / "render-test"
TERRAINS = FOLDER / "terrains.csv"
RESULTS = FOLDER / "render-times.csv"
FRAME = (640, 352)   # Match the preview height in app.py (VIEW - 48).


def prompts():
    with open(HERE / "prompts.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def terrains():
    if not TERRAINS.is_file():
        return {}
    with open(TERRAINS, encoding="utf-8") as f:
        rows = {int(r["number"]): r for r in csv.DictReader(f)}
    return {k: r for k, r in rows.items() if (OUTPUTS / r["folder"] / "metadata.json").is_file()}


def generate():
    made = terrains()
    todo = [r for r in prompts() if int(r["number"]) not in made]
    if not todo:
        print(f"All {len(made)} heightmaps are already made.", flush=True)
        return
    import torch   # noqa: F401
    from model import Generator
    from terrain import settings
    print(f"Loading the model to make {len(todo)} heightmaps at {STEPS} steps...", flush=True)
    generator = Generator(settings()["lora"])
    FOLDER.mkdir(parents=True, exist_ok=True)
    new_file = not TERRAINS.is_file()
    with open(TERRAINS, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["number", "prompt", "seed", "folder"])
        for row in todo:
            out, values, info = generator.run(row["prompt"], "LoRA", int(row["seed"]), STEPS, GUIDANCE)
            writer.writerow([row["number"], row["prompt"], row["seed"], out.name])
            f.flush()
            print(f"{row['number']}/100 made in {info['inference_s']:.1f} s: outputs\\{out.name}", flush=True)


RUNNER = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Terrain Studio render test</title>
<style>
  body { font: 15px "Segoe UI", sans-serif; margin: 24px; color: #222; }
  #status { font-size: 18px; margin-bottom: 4px; } #note { color: #555; margin-bottom: 16px; }
  #warning { color: #b91c1c; font-weight: 600; min-height: 1.4em; }
  iframe { border: 1px solid #ccc; display: block; }
</style></head><body>
<div id="status">Starting...</div>
<div id="note">Keep this tab open and in front (do not minimise or cover the browser) until it says Finished.
A preview whose tab was hidden is measured again.</div>
<div id="warning"></div>
<div id="frame"></div>
<script>
"use strict";
const [W, H] = __FRAME__;
const status = document.getElementById("status"), warning = document.getElementById("warning");
let hiddenDuring = false;
document.addEventListener("visibilitychange", () => { if (document.hidden) hiddenDuring = true; });
const visible = () => new Promise(resolve => {
  if (!document.hidden) return resolve();
  warning.textContent = "Paused: this tab is hidden.";
  const go = () => { if (!document.hidden) { document.removeEventListener("visibilitychange", go); warning.textContent = ""; resolve(); } };
  document.addEventListener("visibilitychange", go);
});
const pause = ms => new Promise(r => setTimeout(r, ms));

async function main() {
  const queue = await (await fetch("queue")).json();
  let done = 0;
  for (let i = 0; i < queue.length; i++) {
    const {number, folder} = queue[i];
    await visible();
    await pause(300);   // let the previous preview's WebGL context go
    status.textContent = `Preview ${done + 1} of ${queue.length} (terrain ${number})`;
    hiddenDuring = false;
    const frame = document.createElement("iframe");
    frame.title = "Interactive 3D terrain";
    frame.style.width = W + "px"; frame.style.height = H + "px";
    frame.src = `/files/${folder}/preview.html`;
    document.getElementById("frame").replaceChildren(frame);
    const {ms} = await (await fetch(`wait/${folder}`)).json();   // returns once the preview has reported its time
    frame.remove();
    if (ms !== null && hiddenDuring) {   // the time includes a hidden spell: throw it away and draw this one again
      await fetch(`discard/${folder}`, {method: "POST"});
      warning.textContent = `Terrain ${number} was measured while the tab was hidden; measuring it again.`;
      i--;
      continue;
    }
    done++;
  }
  status.textContent = "Writing the results...";
  const reply = await (await fetch("finished", {method: "POST", headers: {"Content-Type": "application/json"},
                                                body: JSON.stringify({browser: navigator.userAgent})})).json();
  status.textContent = `Finished: ${reply.measured} of ${reply.total} previews measured. You can close this tab.`;
}
main().catch(e => { status.textContent = "Stopped: " + e.message; });
</script></body></html>"""


def render():
    import uvicorn
    from fastapi import Request
    from fastapi.responses import HTMLResponse
    import app

    made = terrains()
    if len(made) < len(prompts()):
        raise SystemExit(f"Only {len(made)} of {len(prompts())} heightmaps are made. Run the generate part first.")
    config = uvicorn.Config(app.server, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)

    def metadata(name):
        return app.result_folder(name) / "metadata.json"

    @app.server.get("/render-test/", response_class=HTMLResponse)
    def runner():
        return RUNNER.replace("__FRAME__", str(list(FRAME)))

    @app.server.get("/render-test/queue")
    def queue():
        return [dict(number=k, folder=r["folder"]) for k, r in sorted(made.items())
                if "preview_render_ms" not in read_json(OUTPUTS / r["folder"] / "metadata.json")]

    @app.server.get("/render-test/wait/{name}")
    async def wait(name: str):
        path = metadata(name)
        for _ in range(600):   # Allow 60 seconds for WebGL to report.
            try:
                ms = read_json(path).get("preview_render_ms")
            except ValueError:   # The app may still be writing the JSON.
                ms = None
            if ms is not None:
                return {"ms": ms}
            await asyncio.sleep(0.1)
        return {"ms": None}

    @app.server.post("/render-test/discard/{name}")
    def discard(name: str):
        path = metadata(name)
        info = read_json(path)
        info.pop("preview_render_ms", None)
        write_json(path, info)
        return {"discarded": True}

    @app.server.post("/render-test/finished")
    async def finished(request: Request):
        browser = (await request.json()).get("browser", "")
        measured = write_results(made, browser)
        threading.Timer(1, lambda: setattr(server, "should_exit", True)).start()
        return {"measured": measured, "total": len(made)}

    url = f"http://127.0.0.1:{PORT}/render-test/"
    print(f"Opening {url} in the browser. Keep that tab open and in front until it says Finished.", flush=True)
    threading.Timer(2, webbrowser.open, [url]).start()
    server.run()
    print(f"Done. The render times are in {RESULTS}", flush=True)


def write_results(made, browser):
    columns = ["number", "prompt", "seed", "steps", "guidance", "folder", "preview_render_ms", "inference_s",
               "status", "gpu", "browser"]
    measured = 0
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for number, row in sorted(made.items()):
            info = read_json(OUTPUTS / row["folder"] / "metadata.json")
            ms = info.get("preview_render_ms")
            measured += ms is not None
            writer.writerow([number, info["prompt"], info["seed"], info["steps"], info["guidance"], row["folder"],
                             "" if ms is None else round(ms, 1), round(info["inference_s"], 3), info["status"],
                             info["system"]["gpu"], browser])
    return measured


if __name__ == "__main__":
    {"generate": generate, "render": render}[sys.argv[1]]()
