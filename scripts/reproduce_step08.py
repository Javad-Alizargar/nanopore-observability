"""Package, verify and replay the nanopore wall-charge benchmark."""

import argparse
import csv
from hashlib import sha256
import importlib.metadata
import json
from math import isclose
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path("results/step08/reproduction")
MANIFEST = RELEASE / "release_manifest.json"
ARCHIVE = Path("results/step08/nanopore-observability-reproduction-v1.0.0.zip")
ARCHIVE_ROOT = "nanopore-observability"
UPSTREAM = "59e74a7459aa4c1f1900411361f3d0a32e235b67"
SOURCE_GLOBS = (
    "README.md", "CITATION.cff", "LICENSE", "LICENSE-DATA.md", ".gitattributes",
    "protocol/*.json", "tests/test_*.py", "scripts/*.py",
    "results/step0[1-7]/*.json", "results/step0[1-7]/*.csv", "results/step0[1-7]/*.npz",
    "results/step07/*.md", "results/step07/figures/*.png", "results/step07/figures/*.svg",
    "results/step07/evidence/*.json", "results/step07/tables/*.md",
    "results/step08/reproduction/README.md", "results/step08/reproduction/requirements.txt",
)
TEXT_SUFFIXES = {".py", ".mjs", ".json", ".csv", ".svg", ".md", ".txt"}
TOKEN_PATTERN = re.compile(rb"\b(?:sk-[A-Za-z0-9_-]{28,}|gh[pousr]_[A-Za-z0-9_]{24,}|AIza[0-9A-Za-z_-]{35})\b")
BANKS = (
    "results/step03/profile_bank.npz", "results/step04/mechanisms.npz", "results/step05/forward_truth.npz",
    "results/step06/reduced_transport.npz",
)
RENDERERS = ("stage7_physics_figures", "stage7_design_figures", "stage7_validation_figures", "stage7_tables")
FIGURES = ("01", "02", "03", "04", "05", "06", "S01", "S02", "S03")
TALLY_COLUMNS = {
    "n", "covered", "false_nonzero", "wrong_sign", "sign_declared", "model_inadequate",
    "paired_fine_only", "paired_reduced_only", "paired_both_covered", "paired_neither_covered",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256(data).hexdigest()


def revision_data():
    return {
        "upstream_cpc_solver": {
            "url": "https://github.com/Javad-Alizargar/nanopore-da-pinn", "tag": "v0.007", "commit": UPSTREAM,
        },
        "builder": {"python": platform.python_version(), "architecture": platform.machine(),
                    "system": platform.system(), "packages": {name: importlib.metadata.version(name)
                    for name in ("numpy", "scipy", "matplotlib", "Pillow", "requests", "PyYAML")}},
    }


def package():
    paths = sorted({path for pattern in SOURCE_GLOBS for path in ROOT.glob(pattern)})
    entries = {}
    output = ROOT / ARCHIVE
    temporary = output.with_suffix(".partial")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            if not path.is_file() or not path.resolve().is_relative_to(ROOT) or path.resolve() != path:
                raise ValueError(f"Refused unexpected archive input: {path.name}")
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            if path.suffix in TEXT_SUFFIXES and TOKEN_PATTERN.search(data):
                raise ValueError(f"A possible credential was found in {name}.")
            entries[name] = {"sha256": digest(data), "bytes": len(data)}
            add_bytes(archive, name, data)
        if not all(bank in entries for bank in BANKS):
            raise ValueError("The four frozen simulation banks are required in the archive.")
        manifest = json.dumps({"format_version": 1, **revision_data(), "files": entries}, indent=2) + "\n"
        add_bytes(archive, MANIFEST.as_posix(), manifest.encode("utf-8"))
    temporary.replace(output)
    (ROOT / MANIFEST).write_bytes(manifest.encode("utf-8"))
    print(f"Packaged {len(entries)} files in {output.relative_to(ROOT)} ({output.stat().st_size:,} bytes).")


def add_bytes(archive, name, data):
    entry = ZipInfo(f"{ARCHIVE_ROOT}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
    entry.compress_type = ZIP_DEFLATED
    archive.writestr(entry, data, compresslevel=6)


def verified_files(root):
    manifest = read_json(root / MANIFEST)
    entries = manifest["files"]
    if manifest["format_version"] != 1 or not all(name in entries for name in BANKS):
        raise ValueError("Unexpected package format or missing frozen bank.")
    for name, expected in entries.items():
        parts = PurePosixPath(name).parts
        path = root.joinpath(*parts)
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Missing or invalid archive path: {name}")
        content = path.read_bytes()
        if len(content) != expected["bytes"] or digest(content) != expected["sha256"]:
            raise ValueError(f"Unexpected bytes in {name}.")
    return entries


def run(root, *command):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    print(f"Running {' '.join(command)}", flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", *command], cwd=root, env=env, check=True)


def verify():
    entries = verified_files(ROOT)
    run(ROOT, "-m", "unittest", "discover", "-s", "tests", "-q")
    required = [f"figure_{identifier}.json" for identifier in FIGURES] + ["tables.json"]
    for filename in required:
        evidence = read_json(ROOT / "results/step07/evidence" / filename)
        sources = evidence["input_sha256"]
        if not sources or any(name not in entries or entries[name]["sha256"] != value for name, value in sources.items()):
            raise ValueError(f"Missing or changed data source for {filename}.")
        if "panels" in evidence and list(evidence["panels"]) != list("ABCDEF"):
            raise ValueError(f"Invalid panel order in {filename}.")
    verified_files(ROOT)
    print(f"Verified {len(entries)} frozen payload files, unit tests and figure and table source hashes.")


def work_copy(output):
    output = output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Choose a new output directory outside the frozen package.")
    entries = verified_files(ROOT)
    output.mkdir(parents=True)
    for name in (*entries, MANIFEST):
        dst = output / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    return output


def compare(expected, actual, label):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in expected:
            compare(expected[key], actual[key], f"{label}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{label}[{index}]")
    elif type(expected) is float and type(actual) is float and isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-12):
        return
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"Reproduction differs at {label}.")


def rerender(output):
    from PIL import Image

    destination = work_copy(output)
    for script in RENDERERS:
        run(destination, f"scripts/{script}.py")
    asset_folder = Path("results/step07")
    for filename in ("tables.json", *(f"figure_{identifier}.json" for identifier in FIGURES)):
        name = asset_folder / "evidence" / filename
        compare(read_json(ROOT / name), read_json(destination / name), str(name))
    for table in (ROOT / asset_folder / "tables").glob("*.md"):
        regenerated = destination / table.relative_to(ROOT)
        compare(table.read_text(encoding="utf-8"), regenerated.read_text(encoding="utf-8"), table.name)
    for identifier in FIGURES:
        file = asset_folder / "figures" / f"figure_{identifier}.png"
        with Image.open(ROOT / file) as expected, Image.open(destination / file) as actual:
            compare(expected.size, actual.size, file.name)
            actual.verify()
    print(f"Regenerated nine figures and four tables with matching data and captions in {destination}.")


def read_csv(path):
    def value(key, raw):
        if raw in ("True", "False"):
            return raw == "True"
        try:
            return int(raw) if key in TALLY_COLUMNS or key.endswith(tuple(f"_{name}" for name in TALLY_COLUMNS)) else float(raw)
        except ValueError:
            return raw

    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: value(key, raw) for key, raw in row.items()} for row in csv.DictReader(stream)]


def replay(output):
    destination = work_copy(output)
    folder = Path("results/step06")
    run(destination, "scripts/run_stage6_validation.py")
    run(destination, "scripts/stage6_paired_transport.py")
    for filename in ("validation_cells.csv", "paired_transport_cells.csv"):
        name = folder / filename
        compare(read_csv(ROOT / name), read_csv(destination / name), filename)
    for filename in ("validation_summary.json", "paired_transport_summary.json"):
        name = folder / filename
        expected, actual = read_json(ROOT / name), read_json(destination / name)
        stable = (key for key in expected if key not in ("input_sha256", "cells_sha256", "runtime_rows", "runtime_scope"))
        for key in stable:
            compare(expected[key], actual[key], f"{filename}.{key}")
    print(f"Reproduced held-out counts, paired counts and stable Step 6 summaries in {destination}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("package", help="build the frozen ZIP and manifest")
    commands.add_parser("verify", help="check the extracted frozen ZIP contents and tests")
    commands.add_parser("rerender", help="regenerate manuscript graphics and tables in a separate copy").add_argument(
        "output", type=Path, help="new directory outside the frozen package")
    commands.add_parser("replay", help="rerun locked inference from the frozen arrays in a separate copy").add_argument(
        "output", type=Path, help="new directory outside the frozen package")
    args = parser.parse_args()
    if args.command == "package":
        package()
    elif args.command == "verify":
        verify()
    elif args.command == "rerender":
        rerender(args.output)
    elif args.command == "replay":
        replay(args.output)


if __name__ == "__main__":
    main()
