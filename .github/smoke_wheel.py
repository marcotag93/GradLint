"""Install and exercise the release artifact on the smoke runner."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def select_wheel(directory: Path, version: str) -> Path:
    supported = set(sys_tags())
    matches = []
    for path in directory.glob("*.whl"):
        name, release, _, tags = parse_wheel_filename(path.name)
        if name == "gradlint" and str(release) == version and tags & supported:
            matches.append(path.resolve())
    if len(matches) != 1:
        raise SystemExit(f"Expected one compatible gradlint {version} wheel: {matches}")
    return matches[0]


def main() -> None:
    with Path("Cargo.toml").open("rb") as stream:
        version = tomllib.load(stream)["workspace"]["package"]["version"]
    with Path("crates/py/pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    wheel = select_wheel(Path("dist"), version)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(f"{wheel.name} sha256={digest}", flush=True)
    pip = [sys.executable, "-m", "pip", "install"]
    subprocess.run([*pip, *dependencies], check=True)
    subprocess.run(
        [*pip, "--no-index", "--no-deps", "--force-reinstall", str(wheel)], check=True
    )

    import gradlint
    from gradlint import _gradlint

    dist = distribution("gradlint")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if (
        origin.get("url") != wheel.as_uri()
        or origin.get("archive_info", {}).get("hashes", {}).get("sha256") != digest
    ):
        raise SystemExit("Installed wheel origin or digest mismatch")
    if {dist.version, gradlint.__version__, gradlint.core_version()} != {version}:
        raise SystemExit("Manifest, distribution, package and core versions disagree")
    if _gradlint.build_features():
        raise SystemExit("Unexpected optional features in release wheel")
    with zipfile.ZipFile(wheel) as archive:
        for module in (gradlint, _gradlint):
            path = Path(module.__file__).resolve()
            member = path.relative_to(dist.locate_file("").resolve()).as_posix()
            if archive.read(member) != path.read_bytes():
                raise SystemExit(f"Module differs from wheel: {path}")

    cli = Path(sysconfig.get_path("scripts")) / (
        "gradlint.exe" if sys.platform == "win32" else "gradlint"
    )
    banner = subprocess.check_output([cli, "-v"], text=True)
    if f"Version: {version} (core {version}, libdeflate: off)" not in banner:
        raise SystemExit(banner)
    with tempfile.TemporaryDirectory() as tmp:
        scheme = Path(tmp) / "scheme.b"
        scheme.write_text("0 0 0 0\n1 0 0 1000\n0 1 0 1000\n", encoding="ascii")
        report = Path(tmp) / "report.json"
        subprocess.run(
            [cli, "inspect", "--grad", scheme, "--report", report], check=True
        )
        result = json.loads(report.read_text(encoding="utf-8"))
        if result["tool_version"] != version or result["status"] != "PASS":
            raise SystemExit("Unexpected inspect report")


if __name__ == "__main__":
    main()
