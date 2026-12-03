"""Fill content_url and sha256 (and a missing author) in software.json from PyPI.

content_url and sha256 are filled for entries that set `pypi_file`; author, for any entry without one,
from the release's package metadata (names only, as stage1.py reads them; addresses are never copied).
`pypi_file` is the exact PyPI file name of the artifact that was installed (the wheel for the
release environment's platform, or the sdist). Reads https://pypi.org/pypi/<dist>/<version>/json,
or a cached copy in --cache-dir when present (created if missing). An entry PyPI cannot be asked about is
listed at the end; the others are still filled and written. Run once per release after editing software.json.

    python -I fetch_pypi_hashes.py --release DIR [--cache-dir DIR]
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_release_arg, package_authors  # noqa: E402


def release_json(dist, version, cache_dir):
    """PyPI's JSON for one release, or None when PyPI has no such release."""
    cached = cache_dir / f"{dist}_{version}.json" if cache_dir else None
    if cached and cached.exists():
        data = json.loads(cached.read_text())
    else:
        try:
            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{dist}/{version}/json", timeout=30
            ) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(data))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_release_arg(ap)
    ap.add_argument("--cache-dir", type=Path, help="keep PyPI's responses here and reuse them")
    a = ap.parse_args()
    path = a.release / "software.json"
    cfg = json.loads(path.read_text())
    missing = []
    for s in cfg["software"]:
        if not (s.get("pypi_file") or not s.get("author")):
            continue
        try:
            data = release_json(s["dist"], s["version"], a.cache_dir)
        except (OSError, ValueError) as e:  # URLError, HTTPError other than 404, timeouts, bad JSON
            missing.append(f"{s['name']} {s['version']}: PyPI lookup failed ({e}); rerun later")
            continue
        if data is None:
            missing.append(
                f"{s['name']} {s['version']}: not on PyPI; set author (and checksums) by hand"
            )
            continue
        if not s.get("author"):
            info = data.get("info") or {}
            s["author"] = package_authors(info.get("author"), info.get("author_email"))
            print(f"{s['name']} {s['version']}: author {s['author']}")
        if not s.get("pypi_file"):
            continue
        f = {u["filename"]: u for u in data["urls"]}.get(s["pypi_file"])
        if f is None:
            missing.append(f"{s['name']} {s['version']}: no file {s['pypi_file']}")
            continue
        s["content_url"], s["sha256"] = f["url"], f["digests"]["sha256"]
        print(f"{s['name']} {s['version']}: {f['filename']} sha256 {f['digests']['sha256'][:12]}")
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    if missing:
        sys.exit("\n".join(missing))


if __name__ == "__main__":
    main()
