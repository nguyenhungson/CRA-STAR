"""Rebuild the STAR experiment in a fresh directory without editing the paper code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def verify(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def prepare(out, data):
    out.mkdir(parents=True, exist_ok=False)
    repo = out / "repo"
    sources = json.loads((HERE / "source_sha256.json").read_bytes())
    for name in sources:
        src = ROOT / ("docs/UPSTREAM.md" if name == "README.md" else name)
        dest = repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = src.read_bytes().replace(b"\r\n", b"\n")
        if src.suffix != ".py" and name != "config/CRA/CRA_STAR.yml":
            content = content.replace(b"\n", b"\r\n")
        dest.write_bytes(content)
    subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "--no-index",
         "--whitespace=nowarn", str(HERE / "notebook.patch")],
        cwd=repo, check=True, env={**os.environ, "GIT_CEILING_DIRECTORIES": str(out)}
    )
    for name, expected in sources.items():
        verify(repo / name, expected)
    for name in ("run30.py", "test_epochs.py", "export_csv.py", "checkpoint_parts.py",
                 "env.sh", "fetch.sh", "star.yml", "commit.txt", "hashes.json",
                 "requirements-extra.txt"):
        shutil.copyfile(HERE / name, out / name)
    verify(out / "star.yml", sources["config/CRA/CRA_STAR.yml"])
    print(f"Verified {len(sources)} source and configuration files")
    if data is None:
        return
    for name in ("metrics", "ram/clip", "roberta-base", "deps"):
        (out / name).mkdir(parents=True)
    test_dir = data / "test_replay"
    manifest = (test_dir if test_dir.is_dir() else data / "audit") / "test_inputs.json"
    verify(manifest, (HERE / "test_inputs.sha256").read_text().strip())
    files = json.loads((HERE / "hashes.json").read_bytes())
    tests = json.loads(manifest.read_bytes())["sha256"]
    for name, expected in {**files, **tests}.items():
        src = test_dir / Path(name).name if name in tests and test_dir.is_dir() else data / name
        dest = out / "data" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        verify(dest, expected)
    shutil.copyfile(manifest, out / "metrics/test_inputs.json")
    print(f"Verified {len(files) + len(tests)} input files in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "runs/star")
    parser.add_argument("--data", type=Path, help="Downloaded 02_STAR_data or extracted full input ZIP")
    args = parser.parse_args()
    prepare(args.out.resolve(), args.data.resolve() if args.data else None)
