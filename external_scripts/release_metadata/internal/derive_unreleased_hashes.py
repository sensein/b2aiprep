"""SHA-256 per unreleased crate entry, from the tree manifests written by tree_checksums.py.

Each entry's hash is the SHA-256 of a manifest file (header + one sorted row per file: path, size, SHA-256, MD5).
Whole trees use the manifest tree_checksums.py wrote; subsets (feature files, quality metrics, one cohort's part of the
source-audio export) get their own manifest, written next to the others with the same header and row order.
The manifests stay internal: some of their paths carry original participant identifiers. Writes OUT (JSON:
entry -> crate key -> sha256, manifest name, file count, time hashed); copy the sha256 values into the
`unreleased` entries of provenance.json. Keep OUT outside this repository: it names the internal manifest folder.

    python -I derive_unreleased_hashes.py MANIFEST_DIR OUT
"""

import hashlib
import json
import sys
from pathlib import Path

# Top-level folder of the source-audio export that holds the pediatric site's audio; every other folder is adult.
# Placeholder: set it to the real folder name (internal) before running. With the placeholder, no pediatric rows
# match and the script exits.
PEDIATRIC_SITE_FOLDER = "PEDIATRIC_SITE_FOLDER/"

# entry key -> cohort -> (manifest name, row filter or None for the whole manifest)
SPEC = {
    "source-audio": {
        "adult": ("source_audio", lambda p: not p.startswith(PEDIATRIC_SITE_FOLDER)),
        "pediatric": ("source_audio", lambda p: p.startswith(PEDIATRIC_SITE_FOLDER)),
    },
    "bids-tree": {"adult": ("bids_adult", None), "pediatric": ("bids_pediatric", None)},
    "feature-files": {
        "adult": ("bids_adult", lambda p: p.endswith(".pt")),
        "pediatric": ("bids_pediatric", lambda p: p.endswith(".pt")),
    },
    "quality-metrics": {
        "adult": (
            "bids_adult",
            lambda p: p in ("audio_quality_metrics.tsv", "audio_quality_metrics.json"),
        ),
        "pediatric": (
            "bids_pediatric",
            lambda p: p in ("audio_quality_metrics.tsv", "audio_quality_metrics.json"),
        ),
    },
    "deid-registered-tree": {
        "adult": ("deid_registered_adult", None),
        "pediatric": ("deid_registered_pediatric", None),
    },
    "recording-review-output": {"adult": ("recording_review_adult", None)},
    "release-configuration": {
        "adult_registered": ("configs_adult_registered", None),
        "adult_controlled": ("configs_adult_controlled", None),
        "pediatric_registered": ("configs_pediatric_registered", None),
        "pediatric_controlled": ("configs_pediatric_controlled", None),
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: derive_unreleased_hashes.py MANIFEST_DIR OUT")
    mdir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    out = {"manifest_dir": str(mdir), "entries": {}}
    for key, per in SPEC.items():
        out["entries"][key] = {}
        for crate_key, (name, keep) in per.items():
            src = mdir / f"{name}.tsv"
            summary = json.loads((mdir / f"{name}.summary.json").read_text())
            if summary["errors"]:
                sys.exit(f"{name}: tree_checksums reported errors; not using it")
            if keep is None:
                path, rows = src, summary["files"]
            else:
                lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
                body = [ln for ln in lines[1:] if keep(ln.split("\t", 1)[0])]
                if not body:
                    sys.exit(f"{key}/{crate_key}: no rows selected from {name}")
                path = mdir / f"{name}__{key}__{crate_key}.tsv"
                path.write_text(lines[0] + "".join(body), encoding="utf-8")
                rows = len(body)
            out["entries"][key][crate_key] = {
                "sha256": sha256(path),
                "manifest": path.name,
                "files": rows,
                "hashed_utc": summary["finished_utc"],
            }
            print(
                f"{key:24} {crate_key:22} {rows:>8} files  {out['entries'][key][crate_key]['sha256'][:16]}…"
            )
    out_path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
