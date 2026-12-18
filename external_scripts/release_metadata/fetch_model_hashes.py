"""Fill sha256 in software.json for Hugging Face models that name a weight file, from the Hugging Face API.

For each model with `repo`, a 40-character git `revision` and a `file`, asks
https://huggingface.co/api/models/<repo>/paths-info/<revision> for the file's LFS object id, which is the
SHA-256 of the file. Models without a weight file or not on Hugging Face are left alone; one whose
revision is not a commit is printed as skipped. A value already in software.json that differs is reported
and left unchanged unless --replace is given; a lookup that fails is reported and the other models are
still filled. Set HF_TOKEN for gated repositories. Run once per release after editing software.json.

    python -I fetch_model_hashes.py --release DIR [--replace]
"""

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_release_arg  # noqa: E402

REVISION = re.compile(r"[0-9a-f]{40}")


def lfs_sha256(repo, revision, path):
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo}/paths-info/{revision}",
        data=json.dumps({"paths": [path]}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.loads(r.read())
    item = next((i for i in items if i.get("path") == path), None)
    return (item or {}).get("lfs", {}).get("oid")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_release_arg(ap)
    ap.add_argument("--replace", action="store_true", help="overwrite a stored sha256 that differs")
    a = ap.parse_args()
    path = a.release / "software.json"
    cfg = json.loads(path.read_text())
    skipped, problems = [], []
    for m in cfg.get("models", []):
        if not (m.get("repo") and m.get("file")):
            continue
        if not REVISION.fullmatch(str(m.get("revision", ""))):
            skipped.append(f"{m['key']}: revision {m.get('revision')!r} is not a commit")
            continue
        try:
            sha = lfs_sha256(m["repo"], m["revision"], m["file"])
        except (
            OSError,
            ValueError,
        ) as e:  # HTTPError (gated repo without HF_TOKEN), URLError, bad JSON
            problems.append(f"{m['key']}: Hugging Face lookup failed ({e})")
            continue
        if not sha:
            problems.append(f"{m['key']}: {m['file']} has no LFS object at {m['revision'][:12]}")
        elif m.get("sha256") and m["sha256"] != sha and not a.replace:
            problems.append(
                f"{m['key']}: software.json has {m['sha256'][:12]}, Hugging Face {sha[:12]} (not replaced)"
            )
        else:
            print(
                f"{m['key']}: {m['file']} @ {m['revision'][:12]} sha256 {sha[:12]}"
                + (" (unchanged)" if m.get("sha256") == sha else "")
            )
            m["sha256"] = sha
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    for s in skipped:
        print("skipped", s)
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
