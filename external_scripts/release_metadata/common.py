"""Shared helpers for the release RO-Crate builder: release config, slugs, build records."""

import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent

HOSTS = ("physionet", "synapse")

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
    for name, c in cfg["crates"].items():
        if c.get("host") not in HOSTS:
            sys.exit(
                f"release.json: crate {name} has host {c.get('host')!r}; one of {', '.join(HOSTS)}"
            )
    return cfg


def package_authors(author, author_email):
    """Names only: Author, else the names in Author-email ("Name <addr>, ..."); addresses are never copied."""
    return (
        author
        or ", ".join(n.strip(' "') for n in re.findall(r"([^,<]+?)\s*<", author_email or ""))
        or None
    )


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
    """Make fairscape_models importable: an unpacked copy in models_dir, else the installed package.

    A models_dir that does not hold the package is an error, never a silent fallback to the installed one.
    """
    if models_dir:
        models_dir = Path(models_dir).resolve()
        if not (models_dir / "fairscape_models" / "__init__.py").exists():
            sys.exit(f"--fairscape-models {models_dir} has no fairscape_models/ package in it")
        sys.path.insert(0, str(models_dir))
    try:
        import fairscape_models
    except ImportError:
        sys.exit(
            "fairscape-models is not installed (pip install -r requirements.txt) and no --fairscape-models DIR was given"
        )
    where = Path(fairscape_models.__file__).resolve().parent
    if models_dir and where.parent != models_dir:
        sys.exit(f"fairscape_models was already imported from {where}, not from {models_dir}")


def _git(*args):
    r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _tool_version(executable, dist):
    """Version (and git commit, if installed from git) of a package in a command-line tool's own environment.

    executable is the tool's path or command name; the environment's python is the one next to it. Never raises:
    anything it cannot read is recorded as a note.
    """
    if not executable:
        return None
    found = shutil.which(str(executable))
    if not found:
        return {"version": None, "note": f"{executable} not found"}
    python = Path(found).resolve().parent / "python"
    if not python.exists():
        python = Path(found).parent / "python"  # a venv's bin/ symlink may resolve elsewhere
    code = (
        "import json,sys; from importlib import metadata as m; d=m.distribution(sys.argv[1]); "
        "u=json.loads(d.read_text('direct_url.json') or '{}'); "
        "print(json.dumps({'version': d.version, 'commit': (u.get('vcs_info') or {}).get('commit_id'), 'url': u.get('url')}))"
    )
    try:
        r = subprocess.run([str(python), "-I", "-c", code, dist], capture_output=True, text=True)
    except OSError as e:
        return {"version": None, "note": f"could not run {python.name} next to {executable}: {e}"}
    if r.returncode != 0:
        return {"version": None, "note": f"could not read {dist} package metadata"}
    try:
        info = json.loads(r.stdout)
    except ValueError:
        return {"version": None, "note": f"unexpected output reading {dist} package metadata"}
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
            try:
                g = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True)
            except OSError:
                break
            if g.returncode == 0:
                info[key] = (
                    bool(g.stdout.strip()) if key == "uncommitted_changes" else g.stdout.strip()
                )
        info.pop("url")  # a local path, not a source anyone else can use
    return info


def build_record(step, options, tools=None, status=None):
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
    # stored stage-1 outputs are written by builds, so they do not count as uncommitted changes to the builder
    dirty = _git(
        "status",
        "--porcelain",
        "--",
        ".",
        ":(exclude)releases/*/stage1",
        ":(exclude)releases/*/stage1/**",
    )
    record = {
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
    if status is not None:
        record["status"] = status
    return record


def write_build_record(path, step, options, tools=None, status=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_record(step, options, tools, status), indent=1) + "\n")
