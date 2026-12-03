"""Shared helpers for the release RO-Crate builder: release config, slugs, build records."""

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Python packages whose installed versions go into every build record.
RECORDED_PACKAGES = ("fairscape-models", "pydantic", "pyarrow", "synapseclient", "b2aiprep")


def load_config(release_dir):
    """The release's config files merged into one dict: release.json plus software.json and provenance.json.

    release_dir holds everything that changes per release (e.g. releases/v4.0.0); no machine paths.
    """
    release_dir = Path(release_dir)
    if not (release_dir / "release.json").exists():
        sys.exit(f"{release_dir} has no release.json; pass --release releases/<version>")
    cfg = json.loads((release_dir / "release.json").read_text())
    sw = json.loads((release_dir / "software.json").read_text())
    cfg["software"], cfg["models"] = sw["software"], sw.get("models", [])
    cfg["provenance"] = json.loads((release_dir / "provenance.json").read_text())
    cfg["release_dir"] = release_dir
    return cfg


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def add_release_arg(ap):
    ap.add_argument(
        "--release",
        required=True,
        type=Path,
        metavar="DIR",
        help="release config folder, e.g. releases/v4.0.0",
    )


def import_fairscape_models(models_dir=None):
    """Make fairscape_models importable: an unpacked copy in models_dir, else the installed package."""
    if models_dir:
        sys.path.insert(0, str(models_dir))
    try:
        import fairscape_models  # noqa: F401
    except ImportError:
        sys.exit(
            "fairscape-models is not installed (pip install -r requirements.txt) and no --fairscape-models DIR was given"
        )


def _git(*args):
    r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _tool_version(executable, dist):
    """Version (and git commit, if installed from git) of a command-line tool living in its own environment."""
    if not executable:
        return None
    python = Path(executable).resolve().parent / "python"
    code = (
        "import json,sys; from importlib import metadata as m; d=m.distribution(sys.argv[1]); "
        "u=json.loads(d.read_text('direct_url.json') or '{}'); "
        "print(json.dumps({'version': d.version, 'commit': (u.get('vcs_info') or {}).get('commit_id'), 'url': u.get('url')}))"
    )
    r = subprocess.run([str(python), "-I", "-c", code, dist], capture_output=True, text=True)
    if r.returncode != 0:
        return {"version": None, "note": "could not read package metadata"}
    info = json.loads(r.stdout)
    url = info.get("url") or ""
    if not info.get("commit") and url.startswith(
        "file://"
    ):  # installed from a local clone: ask git
        src = url[len("file://") :]
        for key, args in (
            ("commit", ["rev-parse", "HEAD"]),
            ("remote", ["remote", "get-url", "origin"]),
            ("uncommitted_changes", ["status", "--porcelain"]),
        ):
            g = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True)
            if g.returncode == 0:
                info[key] = (
                    bool(g.stdout.strip()) if key == "uncommitted_changes" else g.stdout.strip()
                )
        info.pop("url")  # a local path, not a source anyone else can use
    return info


def build_record(step, options, tools=None):
    """What one build step ran with: Python, package versions, this repo's commit, tool versions, the options."""
    packages = {}
    for dist in RECORDED_PACKAGES:
        try:
            packages[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            packages[dist] = None
    try:
        import fairscape_models

        packages["fairscape-models (imported from)"] = str(Path(fairscape_models.__file__).parent)
    except ImportError:
        pass
    dirty = _git("status", "--porcelain", "--", ".")
    return {
        "step": step,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "builder_commit": _git("rev-parse", "HEAD"),
        "builder_uncommitted_changes": bool(dirty) if dirty is not None else None,
        "packages": packages,
        "tools": {
            name: _tool_version(exe, dist) for name, (exe, dist) in (tools or {}).items() if exe
        },
        "options": {k: str(v) if isinstance(v, Path) else v for k, v in options.items()},
    }


def write_build_record(path, step, options, tools=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_record(step, options, tools), indent=1) + "\n")
