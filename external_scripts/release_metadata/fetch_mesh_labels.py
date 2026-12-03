"""Store the NLM label of every MeSH descriptor the crate text names, for stage2.py to check names against.

Reads the `about` field of each crate_text/<crate>.json ("MeSH: Voice (D014831); ..."), asks
https://id.nlm.nih.gov/mesh/lookup/label?resource=<code> once per descriptor, and writes code -> label to
mesh_labels.json in the release folder (where stage2.py reads it), only once every lookup has succeeded.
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
    out = a.release / "mesh_labels.json"
    labels, mismatches = {}, []
    for n, code in enumerate(sorted(codes)):
        if n:
            time.sleep(1)  # one request a second
        data = lookup(code)
        try:
            found = json.loads(data)
        except ValueError:
            found = None
        if not (isinstance(found, list) and len(found) == 1 and isinstance(found[0], str)):
            sys.exit(f"MeSH {code}: NLM answered {data[:120]!r}, not one label; nothing written")
        labels[code] = found[0]
        for name in sorted(codes[code] - {found[0]}):
            mismatches.append(f"{code}: crate text says {name!r}, NLM says {found[0]!r}")
    out.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(codes)} MeSH descriptors -> {out}")
    if mismatches:
        sys.exit("\n".join(mismatches))


if __name__ == "__main__":
    main()
