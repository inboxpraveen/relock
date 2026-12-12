"""Check the installed wheel from a clean Python 3.13 environment before publishing."""

import json
import runpy
from importlib import metadata
from pathlib import Path

import tomllib

import relock_memory
from relock_memory.integrations.http import openapi

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with (ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    installed = metadata.distribution(project["name"])
    if not Path(relock_memory.__file__).resolve().is_relative_to(installed.locate_file("").resolve()):
        raise SystemExit("Expected to import the installed wheel. Run with python -I in a fresh venv.")
    extra = {d.name for d in metadata.distributions()} - {"pip", project["name"]}
    if extra:
        raise SystemExit(f"Unexpected packages in the core environment: {sorted(extra)}")

    spec = json.loads((ROOT / "docs/openapi.json").read_text(encoding="utf-8"))
    versions = {"project": project["version"], "wheel": installed.version,
                "runtime": relock_memory.__version__, "OpenAPI": spec["info"]["version"]}
    if len(set(versions.values())) != 1:
        raise SystemExit(f"Release versions disagree: {versions}")
    if spec != openapi():
        raise SystemExit("Regenerate docs/openapi.json from the release build.")
    runpy.run_path(str(ROOT / "examples/04_review_and_impact.py"), run_name="__main__")
    print(f"Verified {installed.name} {installed.version} from {relock_memory.__file__}")


if __name__ == "__main__":
    main()
