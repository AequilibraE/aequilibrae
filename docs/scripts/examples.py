"""Convert the example scripts to notebooks, execute them and save a thumbnail for each.

Usage, from the repository root (with AequilibraE importable):

    python docs/scripts/examples.py [--jobs N] [PATH ...]

PATH is an example script or a folder of them under docs/python/examples (default: all of them).
Each plot_<name>.py becomes <name>.ipynb and <name>.jpg next to it. Quarto renders the executed notebooks as they are.
(A notebook cannot share its file name with a script: Quarto would take it for an intermediate file and skip it.)

Thumbnail: docs/python/images/examples/<name>.jpg when it exists (for examples whose output is a map or a table),
else the figure number N given by a `# thumbnail: N` comment in the script (1 is the first image output),
else the first image output, else the default icon of the example's module.
"""

import argparse
import asyncio
import base64
import io
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient
from PIL import Image

DOCS = Path(__file__).resolve().parent.parent
EXAMPLES = DOCS / "python" / "examples"
CURATED = DOCS / "python" / "images" / "examples"
CELL_TIMEOUT = 1200  # seconds; the slowest cells download and process whole transit feeds

ICONS = {
    "Project": "zone",
    "Run module": "timetable",
    "Network": "network",
    "Path computation": "route",
    "Traffic assignment": "assignment",
    "Distribution": "matrix",
    "Public transport": "bus",
    "Route choice": "intersection",
    "Other applications": "travel-time",
}


def notebook_path(script: Path):
    return script.with_name(script.stem.removeprefix("plot_") + ".ipynb")


def convert(script: Path):
    nb = jupytext.read(script)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook = notebook_path(script).name
    box = (
        '::: {.ae-related title="Download this example"}\n'
        f'- [Jupyter notebook]({notebook}){{download="{notebook}" data-noresolveinput="true"}}\n'
        f'- [Python script]({script.name}){{download="{script.name}"}}\n'
        ":::"
    )
    nb.cells.insert(1, nbformat.v4.new_markdown_cell(box))
    return nb


def front_matter_add(nb, **fields):
    """Adds keys to the YAML front matter, which Quarto reads from the first raw cell."""
    lines = nb.cells[0].source.split("\n")
    extra = []
    for key, value in fields.items():
        extra += [f"{key}:"] + [f"  - {v}" for v in value] if isinstance(value, list) else [f"{key}: {value}"]
    nb.cells[0].source = "\n".join(lines[:-1] + extra + lines[-1:])


def thumbnail(nb, script: Path):
    images = [
        o["data"]["image/png"]
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.outputs
        if o.get("output_type") in ("display_data", "execute_result") and "image/png" in o.get("data", {})
    ]
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    marked = [m.group(1) for source in code for m in re.finditer(r"^# thumbnail: (\d+)", source, re.M)]
    curated = CURATED / notebook_path(script).with_suffix(".jpg").name
    if curated.exists():
        img = Image.open(curated)
    elif images:
        data = images[min(int(marked[0]) if marked else 1, len(images)) - 1]
        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    else:
        return False
    img.thumbnail((800, 800))
    img.convert("RGB").save(notebook_path(script).with_suffix(".jpg"), quality=85)
    return True


def run(script: Path):
    """Executes one example. Returns (name, seconds, error or None)."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    start = time.time()
    nb = convert(script)
    ipynb = notebook_path(script)
    try:
        resources = {"metadata": {"path": str(script.parent)}}
        for attempt in range(2):
            try:
                NotebookClient(nb, timeout=CELL_TIMEOUT, kernel_name="python3", resources=resources).execute()
                break
            except RuntimeError as e:
                # Kernels started in parallel can race for a port, and that kernel never starts: start one more
                if attempt or "Kernel didn't respond" not in str(e):
                    raise
        # A failing display (for example a map that cannot be serialised) is an error output, not an exception
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
        if errors:
            raise RuntimeError(f"{errors[0].ename}: {errors[0].evalue}")
    except Exception as e:
        nbformat.write(nb, ipynb)
        message = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
        return script.name, time.time() - start, (message.strip().splitlines() or [repr(e)])[-1]
    category = re.search(r"categories: \[(.*)\]", nb.cells[0].source).group(1)
    jpg = ipynb.with_suffix(".jpg")
    jpg.unlink(missing_ok=True)
    image = jpg.name if thumbnail(nb, script) else f"../../../assets/icons/{ICONS[category]}.svg"
    front_matter_add(nb, image=image, resources=[script.name, ipynb.name])
    nbformat.write(nb, ipynb)
    return script.name, time.time() - start, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*", type=Path, help="example scripts or folders (default: all)")
    parser.add_argument("--jobs", type=int, default=4, help="notebooks to execute in parallel")
    args = parser.parse_args()

    scripts = []
    for p in args.paths or [EXAMPLES]:
        scripts += [p] if p.suffix == ".py" else sorted(p.glob("**/*.py") if p.is_dir() else [])
    if not scripts:
        sys.exit("No example scripts found")

    start = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(run, s.resolve()) for s in scripts]):
            name, seconds, error = future.result()
            print(f"{'FAILED' if error else 'ok':7}{seconds:7.0f}s  {name}", flush=True)
            if error:
                failures.append((name, error))
    print(f"{len(scripts) - len(failures)} of {len(scripts)} examples executed in {time.time() - start:.0f}s")
    if failures:
        sys.exit("Failed examples:\n" + "\n".join(f"  {n}: {e}" for n, e in failures))


if __name__ == "__main__":
    main()
