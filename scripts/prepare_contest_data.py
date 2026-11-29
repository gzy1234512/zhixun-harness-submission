"""Collect and verify official public task projections, without changing source packages."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse, quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

from vendor.reference.A.baselines.data import read_dataset
from vendor.reference.A.baselines.model import Model

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1", "C": "cpu-c-guide-20261110-v1"}


def digest(path):
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def required_files(key):
    return ("checkpoint.npz", "training.json", "baseline-info.json", "public/train.jsonl",
            "public/validation.jsonl", f"baselines/configs/{key}.json")


def download_package(base_url, key, token, directory):
    if urlparse(base_url).scheme != "https":
        raise ValueError("platform downloads require an HTTPS base URL")
    request = Request(base_url.rstrip("/") + "/api/v1/baselines/" + quote(PACKAGES[key]) + "/download",
                      headers={"Authorization": "Bearer " + token})
    with urlopen(request, timeout=120) as response:
        raw = response.read(128 * 1024 * 1024 + 1)
    if len(raw) > 128 * 1024 * 1024:
        raise ValueError("task archive exceeds 128 MiB")
    # Select known members only, never extract arbitrary archive paths or executable hooks.
    with ZipFile(io.BytesIO(raw)) as archive:
        info_members = [n for n in archive.namelist() if n == "baseline-info.json" or n.endswith("/baseline-info.json")]
        if len(info_members) != 1:
            raise ValueError("expected one official task package in the ZIP")
        prefix = info_members[0][:-len("baseline-info.json")]
        for name in required_files(key):
            item = archive.getinfo(prefix + name)
            if item.file_size > 128 * 1024 * 1024 or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("invalid task archive member")
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(item))
    return directory


def inspect_package(directory, key):
    for name in required_files(key):
        path = directory / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError(f"{key}: missing or invalid package member {name}")
    info = json.loads((directory / "baseline-info.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    if info.get("id") != PACKAGES[key] or info.get("dataset_key") != key or report.get("profile") != key:
        raise ValueError(f"{key}: package identity mismatch")
    checks = {"checkpoint.npz": report["checkpoint_sha256"], "public/train.jsonl": report["train_sha256"],
              "public/validation.jsonl": report["validation_sha256"],
              f"baselines/configs/{key}.json": report["profile_sha256"]}
    if info["checkpoint_sha256"] != checks["checkpoint.npz"]:
        raise ValueError(f"{key}: inconsistent checkpoint provenance")
    for name, expected in checks.items():
        if digest(directory / name) != expected:
            raise ValueError(f"{key}: hash mismatch for {name}")
    model = Model.load(directory / "checkpoint.npz")
    task, classes = model.meta["task"], model.meta["classes"]
    if key == "B" and (task != "regression" or model.meta.get("target_unit") != "minutes"):
        raise ValueError("B must use official remaining-life labels in minutes")
    train = read_dataset(directory / "public/train.jsonl", task, classes, model.meta["paths"])
    validation = read_dataset(directory / "public/validation.jsonl", task, classes, model.meta["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError(f"{key}: training and validation IDs overlap")
    if len(train["ids"]) != report["train_rows"] or len(validation["ids"]) != report["validation_rows"]:
        raise ValueError(f"{key}: row counts differ from the official report")
    return {"package": PACKAGES[key], "task": task, "train_rows": len(train["ids"]),
            "validation_rows": len(validation["ids"]), "features": len(model.meta["paths"]),
            "target_unit": model.meta.get("target_unit", "class" if key == "A" else "cycles"),
            "files": {name: {"sha256": digest(directory / name), "size_bytes": (directory / name).stat().st_size}
                      for name in required_files(key)}}


def collect(source_root, output_root, tasks, *, verify_only=False, base_url=None, token=None):
    if not tasks or len(set(tasks)) != len(tasks) or any(key not in PACKAGES for key in tasks):
        raise ValueError("tasks must contain unique keys from ABC")
    with tempfile.TemporaryDirectory(prefix="contest-data-") as temporary:
        sources, manifests = {}, {}
        for key in tasks:
            directory = Path(source_root) / PACKAGES[key] if source_root is not None else download_package(
                base_url, key, token, Path(temporary) / key)
            sources[key] = directory
            manifests[key] = inspect_package(directory, key)
        if verify_only:
            return manifests
        # Check all destinations before writing. Existing differing data are never overwritten.
        for key in tasks:
            for name in required_files(key):
                destination = Path(output_root) / key / name
                if destination.is_symlink() or (destination.exists() and (
                        not destination.is_file() or digest(destination) != digest(sources[key] / name))):
                    raise ValueError(f"refusing to overwrite different destination: {destination}")
        for key in tasks:
            for name in required_files(key):
                destination = Path(output_root) / key / name
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(sources[key] / name, destination)
        return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-root", type=Path, help="Parent of the downloaded cpu-*-v1 directories")
    source.add_argument("--download", action="store_true", help="Download official packages using a platform session token")
    parser.add_argument("--base-url", default="https://rsi-index.115.zone")
    parser.add_argument("--token-env", default="RSI_PLATFORM_TOKEN", help="Environment variable containing a platform session token")
    parser.add_argument("--tasks", default="ABC")
    parser.add_argument("--output-root", type=Path, default=ROOT / "vendor/reference")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    token = os.environ.get(args.token_env) if args.download else None
    if args.download and not token:
        parser.error("set the platform token environment variable before --download")
    try:
        manifest = collect(args.source_root, args.output_root, args.tasks, verify_only=args.verify_only,
                           base_url=args.base_url, token=token)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"data collection failed: {exc}\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
