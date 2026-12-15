import re
import secrets
import sys
import threading
import traceback
import webbrowser

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from terrain import (ATTRIBUTES, BASE_MODELS, CARDS, CATEGORIES, CEILING, CHIP, FLOOR, OUTPUTS, PARTS, SPACING, TIPS,
                     check_description, describe, display_image, join_description, keep_trained, parse_description,
                     read_json, read_manifest, settings, trained_options, write_json)

MAX_SEED = 2**32 - 1
ANY = "Any"
TITLES = {"terrain": "Terrain type", "elevation": "Overall elevation", "slope": "Steepness",
          "roughness": "Surface roughness", "relief": "Feature intensity"}
VIEW = 400
RUN_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
FILES = {"heightmap.png": "image/png", "metadata.json": "application/json", "preview.html": "text/html"}
SAME, DIFFERENT = '<b style="color: #1a9447">same</b>', '<b style="color: #ef4444">different</b>'
# The first example is the default for each preset.
EXAMPLES = {
    "mountains": [("High peaks", "mountains, high elevation, steep slopes, rugged, strong relief"),
                  ("Mid-height peaks", "mountains, mid elevation, steep slopes, rugged, strong relief"),
                  ("High ranges", "mountains, high elevation, moderate slopes, rugged, strong relief"),
                  ("Mid-height ranges", "mountains, mid elevation, moderate slopes, rugged, strong relief")],
    "valleys": [("Gentle valleys", "valleys, mid elevation, gentle slopes, rolling, moderate relief"),
                ("Deep highland valleys", "valleys, high elevation, moderate slopes, rugged, strong relief"),
                ("Gentle highland valleys", "valleys, high elevation, gentle slopes, rolling, moderate relief"),
                ("Rugged valleys", "valleys, mid elevation, moderate slopes, rugged, moderate relief")],
    "hills": [("Lowland hills", "hills, low elevation, moderate slopes, rugged, moderate relief"),
              ("Rugged hills", "hills, mid elevation, moderate slopes, rugged, moderate relief"),
              ("Rolling hills", "hills, mid elevation, moderate slopes, rolling, moderate relief"),
              ("Tall hills", "hills, mid elevation, moderate slopes, rugged, strong relief")],
    "canyons": [("Shallow canyons", "canyons, mid elevation, moderate slopes, rugged, moderate relief"),
                ("Deep canyons", "canyons, mid elevation, moderate slopes, rugged, strong relief")],
    "plateaus": [("Mid-height plateaus", "plateaus, mid elevation, gentle slopes, rolling, moderate relief"),
                 ("Lowland plateaus", "plateaus, low elevation, gentle slopes, rolling, moderate relief")],
    "ridges": [("Rugged ridges", "ridges, mid elevation, moderate slopes, rugged, moderate relief"),
               ("Gentle ridges", "ridges, low elevation, gentle slopes, rolling, moderate relief")],
    "plains": [("Smooth plains", "plains, low elevation, gentle slopes, smooth, subtle relief"),
               ("Rolling plains", "plains, low elevation, gentle slopes, rolling, subtle relief")],
}
CSS = """
.choices label input { position: absolute; opacity: 0; pointer-events: none; }
.choices label span { margin-left: 0; }
.choices label:has(input:focus-visible) { outline: 2px solid var(--color-accent); }
#cards .grid-wrap { height: auto; min-height: 0; max-height: none; overflow: visible; padding-top: 36px; }
#cards .thumbnail-item.selected { box-shadow: 0 0 0 3px var(--color-accent); }
.note p { font-size: var(--text-sm); color: var(--body-text-color-subdued); }
.prose.notice { border: 2px solid var(--border-color-primary); border-radius: var(--radius-lg);
                padding: var(--spacing-lg) var(--spacing-xl); }
.prose.green { border-color: #22c55e; background: #22c55e1a; }
.prose.yellow { border-color: #eab308; background: #eab3081a; }
.prose.red { border-color: #ef4444; background: #ef44441a; }
#advanced { max-width: 440px; margin-left: 0; }
html:has(.block.fullscreen) { overflow: hidden; }
.block.fullscreen::after { content: "Press Esc to go back"; position: absolute; bottom: 12px; left: 0; right: 0;
                           text-align: center; color: var(--body-text-color-subdued); }
"""

_generator = None


def generator():
    global _generator
    if _generator is None:
        from model import Generator   # Defer PyTorch imports until the first generation.
        _generator = Generator(settings()["lora"])
    return _generator


def compare(info):
    """Return (attribute, requested term or None, measured term) for each field."""
    asked = parse_description(info["prompt"])
    measured = describe(info["measured_category"] or "no clear type", info["measurements"]).split(", ")
    return [(part, asked.get(part), got) for part, got in zip(PARTS, measured)]


def notice(colour, text):
    return gr.update(value=text, elem_classes=["notice", colour])


def verdict(info):
    if info["status"] != "ok":
        return notice("red", f"**This heightmap has a problem:** {'; '.join(info['failures'])}. "
                             "Generate again or change the description.")
    different = [f"**{got}** instead of {want}" for _, want, got in compare(info) if want and want != got]
    if different:
        return notice("yellow", f"**Not an exact match:** the result measures as {', '.join(different)}. "
                                "Generate again for a different terrain.")
    return notice("green", "**Matches your description.**")


def information(name, info):
    numbers = {"terrain": "",
               "elevation": f"({info['measurements']['elevation_quantiles_m'][2]:,.0f} m median)",
               "slope": f"({info['measurements']['mean_slope_deg']:.1f}° average)",
               "roughness": f"({info['measurements']['roughness_m']:.1f} m)",
               "relief": f"({info['measurements']['relief_m']:,.0f} m range)"}
    # Invalid heightmaps can still fall within the requested ranges.
    valid = info["status"] == "ok"
    table = ["| | Requested | Measured in the result | |", "|---|---|---|---|",
             f"| Usable heightmap | yes | {'yes' if valid else 'no'} | {SAME if valid else DIFFERENT} |"]
    for part, want, got in compare(info):
        mark = "" if want is None or not valid else SAME if want == got else DIFFERENT
        table.append(f"| {TITLES[part]} | {want or 'any'} | {got} {numbers[part]} | {mark} |")
    model = f"LoRA from run {info['lora']['run']}, epoch {info['lora']['epoch']}" if info["lora"] else "untuned baseline"
    return "\n\n".join([
        f"**Description:** {info['prompt']}",
        "\n".join(table),
        f"**Settings:** {BASE_MODELS[info['base_model']]['title']}, {model} · seed {info['seed']} · "
        f"{info['steps']} steps · text guidance {info['guidance']:g}. "
        "The same description, seed and settings recreate this terrain.",
        f"**Time:** generation {info['inference_s']:.1f} s · processing {info['processing_s']:.2f} s · "
        "the 3D preview shows its own drawing time at its bottom right.",
        f"**File:** {CHIP} × {CHIP} pixels, 16-bit, {CHIP * SPACING / 1000:g} km across at {SPACING:g} m per pixel. "
        f"Pixel value 0 is {FLOOR:,.0f} m and 65,535 is {CEILING:,.0f} m, so in an image viewer the file looks darker "
        f"and lower in contrast than the preview. Saved in outputs\\{name}.",
    ])


def build_ui():
    cfg = settings()
    supported = {r["caption"] for r in read_manifest() if r["split"] == "train"}
    has_lora = bool(cfg["lora"])
    base = BASE_MODELS[cfg["base_model"]]
    start = EXAMPLES[CATEGORIES[0]][0][1]
    first = parse_description(start)
    options = trained_options(first, supported)

    def buttons(terms):
        return [ANY, *[(term.split()[0].capitalize(), term) for term in terms]]

    def tip_for(kind):
        return f"**{kind.capitalize()}.** {TIPS[kind]}"

    def examples_for(kind):
        return dict(samples=[[text] for _, text in EXAMPLES[kind]], sample_labels=[name for name, _ in EXAMPLES[kind]],
                    label=f"Examples for {kind} (click one to use it)")

    def show(description):
        """Return updates in the same order as synced."""
        chosen = parse_description(description)
        kind = chosen["terrain"]
        allowed = trained_options(chosen, supported)
        return [description, gr.update(visible=False), gr.update(selected_index=CATEGORIES.index(kind)), kind,
                tip_for(kind),
                *[gr.update(choices=buttons(allowed[g]), value=chosen.get(g, ANY)) for g in ATTRIBUTES],
                gr.Dataset(**examples_for(kind))]

    def typed(text):
        try:
            return show(check_description(text, supported))
        except ValueError as problem:
            return [gr.skip(), gr.update(value=f"**Invalid description.** {problem}", visible=True),
                    *[gr.skip()] * (len(synced) - 2)]

    def pick_type(kind, card: gr.SelectData):
        """Ignore selection events triggered by show() moving the highlight."""
        if CATEGORIES[card.index] == kind:
            return [gr.skip()] * len(synced)
        return show(EXAMPLES[CATEGORIES[card.index]][0][1])

    def pick_details(kind, *details):
        wanted = {"terrain": kind, **{g: d for g, d in zip(ATTRIBUTES, details) if d and d != ANY}}
        return show(join_description(keep_trained(wanted, supported)))

    def generate(text, mode, seed, new_seed, steps, guidance, progress=gr.Progress()):
        try:
            description = check_description(text, supported)
        except ValueError:   # typed() already displays the validation error.
            return [gr.skip()] * 7
        if new_seed or seed is None:
            seed = secrets.randbelow(MAX_SEED + 1)
        progress(0, desc="Starting" if _generator else "Loading the model (first run only)")
        try:
            folder, values, info = generator().run(
                description, mode, int(seed), int(steps), float(guidance),
                on_step=lambda done, total: progress((done, total), desc="Shaping the terrain"))
        except (Exception, SystemExit) as problem:
            traceback.print_exc()
            reason = str(problem)
            if "out of memory" in reason.lower():
                reason = "The graphics card ran out of memory. Close other programs that use it, then try again."
            return [notice("red", f"**The terrain could not be generated.** {reason}"), *[gr.skip()] * 6]
        name = folder.name
        return [verdict(info), display_image(values),
                f'<iframe src="/files/{name}/preview.html" title="Interactive 3D terrain" '
                f'style="width:100%;height:{VIEW - 48}px;border:0"></iframe>',   # Allow 48 px for the label and frame.
                gr.update(link=f"/files/{name}/heightmap.png", interactive=True),
                gr.update(link=f"/files/{name}/metadata.json", interactive=True),
                information(name, info), seed]

    with gr.Blocks(title="Terrain Studio") as ui:
        gr.Markdown("# Terrain Studio\nDescribe a terrain, generate a 16-bit heightmap and explore it in 3D. "
                    "Everything runs on this computer.")
        if not has_lora:
            gr.Markdown('No LoRA is chosen under "lora" in settings.json, so only the untuned baseline can run.',
                        elem_classes=["notice", "yellow"])
        gr.Markdown("**Terrain description.** Choose from the options below, or type it yourself.")
        with gr.Row(equal_height=True):
            prompt = gr.Textbox(start, label="Terrain description", show_label=False, container=False, scale=5,
                                max_length=100,
                                placeholder="mountains, high elevation, steep slopes, rugged, strong relief")
            go = gr.Button("Generate Terrain", variant="primary", size="md", scale=1)
        message = gr.Markdown(visible=False, elem_classes=["notice", "red"])
        with gr.Row():
            with gr.Column(scale=2):
                kind = gr.State(first["terrain"])
                terrain = gr.Gallery([(str(CARDS / f"{c}.png"), c.capitalize()) for c in CATEGORIES],
                                     label="Terrain presets (pictures: real terrain, seen from above)",
                                     columns=4, selected_index=0, allow_preview=False, object_fit="cover",
                                     buttons=[], interactive=False, elem_id="cards")
                tip = gr.Markdown(tip_for(first["terrain"]))
                samples = gr.Dataset(components=["textbox"], **examples_for(first["terrain"]))
            with gr.Column(scale=3):
                result = gr.Markdown("Press **Generate Terrain** to create a heightmap. "
                                     "The first run takes longer while the model loads.", elem_classes="notice")
                with gr.Row():
                    with gr.Column(min_width=260):
                        heightmap = gr.Image(label="Heightmap (brighter is higher)", type="pil", format="png",
                                             interactive=False, height=VIEW, buttons=["fullscreen"])
                    with gr.Column(min_width=260):
                        preview = gr.HTML("The interactive 3D preview appears here after generation.",
                                          label="3D preview", show_label=True, container=True, min_height=VIEW - 48)
                with gr.Row():
                    download_png = gr.Button("Download Heightmap (16-bit PNG)", size="md", interactive=False)
                    download_json = gr.Button("Download Metadata (JSON)", size="md", interactive=False)
                with gr.Accordion("Result details: measurements, seed and settings, file format", open=False):
                    info = gr.Markdown("The details of a result appear here after generation.")
        gr.Markdown("**Terrain details.** Only combinations the model was trained on are offered.")
        with gr.Row():
            details = [gr.Radio(buttons(options[g]), value=first.get(g, ANY), label=TITLES[g], info=TIPS[g],
                                elem_classes="choices") for g in ATTRIBUTES]
        with gr.Accordion("Advanced settings", open=False, elem_id="advanced"):
            models = [("Terrain-trained (LoRA)", "LoRA"), ("Baseline (untuned)", "Baseline")]
            mode = gr.Radio(models if has_lora else models[1:], value="LoRA" if has_lora else "Baseline",
                            label="Model", elem_classes="choices",
                            info=f"The baseline is {base['title']} without terrain training, kept for comparison.")
            new_seed = gr.Checkbox(True, label="New seed every time",
                                   info="Untick to keep the seed below and recreate a terrain.")
            seed = gr.Number(42, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, interactive=False)
            steps = gr.Slider(10, 100, value=cfg["steps"], step=1, label="Denoising steps",
                              info="More steps take longer and can add detail.")
            guidance = gr.Slider(1, 15, value=cfg["guidance"], step=0.5, label="Text guidance",
                                 info="How strongly the description steers the result.")
        gr.Markdown("Generated terrain is synthetic. It does not show real places and is not suitable for engineering, "
                    "navigation or safety-critical work. The terrain model learns from Copernicus DEM GLO-30 elevation "
                    "data: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space "
                    "GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. "
                    f"Base model: {base['title']}, licence {base['licence']}.", elem_classes="note")

        synced = [prompt, message, terrain, kind, tip, *details, samples]
        quiet = dict(show_progress="hidden")
        prompt.blur(typed, prompt, synced, **quiet)
        terrain.select(pick_type, kind, synced, **quiet)
        samples.click(lambda sample: show(sample[0]), samples, synced, **quiet)
        for detail in details:
            detail.input(pick_details, [kind, *details], synced, **quiet)
        new_seed.change(lambda on: gr.update(interactive=not on), new_seed, seed, **quiet)
        gr.on([go.click, prompt.submit], typed, prompt, synced, **quiet).then(
            generate, [prompt, mode, seed, new_seed, steps, guidance],
            [result, heightmap, preview, download_png, download_json, info, seed], show_progress_on=heightmap)
    return ui


server = FastAPI()


def result_folder(name):
    if not RUN_NAME.fullmatch(name) or not (OUTPUTS / name).is_dir():
        raise HTTPException(404)
    return OUTPUTS / name


@server.get("/files/{name}/{file}")
def result_file(name: str, file: str):
    """Serve the preview inline and the heightmap and metadata as downloads."""
    if file not in FILES:
        raise HTTPException(404)
    path = result_folder(name) / file
    if file == "preview.html":
        return FileResponse(path, media_type=FILES[file])
    return FileResponse(path, media_type=FILES[file], filename=f"{name}-{file}")


@server.post("/files/{name}/render-time")
async def render_time(name: str, request: Request):
    """Record the first preview render time in milliseconds."""
    path = result_folder(name) / "metadata.json"
    ms = (await request.json()).get("render_ms")
    if not isinstance(ms, (int, float)) or not 0 <= ms < 3_600_000:
        raise HTTPException(400)
    info = read_json(path)
    info.setdefault("preview_render_ms", ms)   # Keep the first render time.
    write_json(path, info)
    return {"saved": True}


def launch(port, open_browser):
    theme = gr.themes.Default(font=["Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"])
    theme.set(
        checkbox_label_border_color_selected="*color_accent", checkbox_label_border_color_selected_dark="*color_accent",
        checkbox_label_background_fill_selected="*color_accent_soft",
        checkbox_label_background_fill_selected_dark="*color_accent_soft",
        input_padding="*spacing_md",
        body_text_color_subdued="*neutral_500")
    app = gr.mount_gradio_app(server, build_ui(), path="/", theme=theme, css=CSS, footer_links=["gradio"],
                              ssr_mode=False)
    url = f"http://127.0.0.1:{port}/"
    print(f"Terrain Studio is running at {url}  (close this window to stop)", flush=True)
    if open_browser:
        threading.Timer(2, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    args = sys.argv[2:]
    launch(int(args[args.index("--port") + 1]) if "--port" in args else 7860, "--no-browser" not in args)
