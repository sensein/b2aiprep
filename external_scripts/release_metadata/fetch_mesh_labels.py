"""Store the NLM label of every MeSH descriptor the crate text names, for stage2.py to check names against.

Reads the `about` field of each crate_text/<crate>.json ("MeSH: Voice (D014831); ..."), asks
https://id.nlm.nih.gov/mesh/lookup/label?resource=<code> once per descriptor, and writes the response to
mesh/<code>.json in the release folder (where stage2.py reads it) once it parses as a list of labels.
Run once per release after the crate text is final.

    python -I fetch_mesh_labels.py --release DIR
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import add_release_arg  # noqa: E402
from stage2 import MESH_TERM  # noqa: E402


def lookup(code, attempts=4):
    """One NLM label lookup; the service drops connections at times, so retry with a growing pause."""
    req = urllib.request.Request(
        f"https://id.nlm.nih.gov/mesh/lookup/label?resource={code}",
        headers={"User-Agent": "b2aiprep-release-metadata", "Accept": "application/json"},
    )
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except OSError as e:  # URLError, RemoteDisconnected, timeouts
            if i == attempts - 1:
                sys.exit(
                    f"MeSH {code}: NLM lookup failed {attempts} times ({type(e).__name__}); try again later"
                )
            time.sleep(10 * (i + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_release_arg(ap)
    a = ap.parse_args()
    codes = {}
    for f in sorted((a.release / "crate_text").glob("*.json")):
        about = json.loads(f.read_text()).get("about") or ""
        for name, code in MESH_TERM.findall(about if isinstance(about, str) else ""):
            codes.setdefault(code, set()).add(name.strip())
    out = a.release / "mesh"
    out.mkdir(parents=True, exist_ok=True)
    mismatches = []
    for n, code in enumerate(sorted(codes)):
        if n:
            time.sleep(1)  # one request a second
        data = lookup(code)
        try:
            labels = json.loads(data)
        except ValueError:
            labels = None
        if not (isinstance(labels, list) and all(isinstance(x, str) for x in labels)):
            sys.exit(
                f"MeSH {code}: NLM answered {data[:120]!r}, not a list of labels; nothing written for it"
            )
        (out / f"{code}.json").write_bytes(data)
        for name in sorted(codes[code] - set(labels)):
            mismatches.append(f"{code}: crate text says {name!r}, NLM says {labels}")
    print(f"{len(codes)} MeSH descriptors -> {out}")
    if mismatches:
        sys.exit("\n".join(mismatches))


if __name__ == "__main__":
    main()
