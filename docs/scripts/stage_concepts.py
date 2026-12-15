"""Stage grouped Concepts pages at their published paths."""

import argparse
import json
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent


def stage_concepts(project):
    source = DOCS / "concepts"
    destination = project / "concepts"
    paths = {}
    for pattern in ("*.qmd", "*.ipynb", "*/*.qmd", "*/*.ipynb"):
        for page in sorted(source.glob(pattern)):
            output = destination / page.name
            if output in paths:
                raise ValueError(f"{page} and {paths[output]} publish to {output.name}")
            paths[output] = page

    destination.mkdir(parents=True)
    shutil.copytree(source / "images", destination / "images")
    data_model = source / "project" / "data-model"
    for page in sorted(data_model.glob("*.qmd")):
        paths[destination / "data-model" / page.name] = page

    source_paths = {}
    for output, page in paths.items():
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(page, output)
        source_paths[output.relative_to(project).as_posix()] = page.relative_to(DOCS).as_posix()

    # JSON is valid YAML. Quarto reads the source paths for the Edit this page links.
    (destination / "_metadata.yml").write_text(
        json.dumps({"ae-source-paths": source_paths}, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", help="Quarto project that will receive the Concepts pages")
    args = parser.parse_args()
    if args.project is not None:
        stage_concepts(args.project)
        return

    preview = DOCS / "_preview"
    shutil.rmtree(preview, ignore_errors=True)
    stage_concepts(preview)
    for name in ("assets", "python", "theme", "_extensions", "_templates"):
        shutil.copytree(DOCS / name, preview / name)
    for name in ("_quarto.yml", "index.qmd", "objects.json"):
        shutil.copy2(DOCS / name, preview / name)


if __name__ == "__main__":
    main()
