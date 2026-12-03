"""Match the authors' institutions to ROR IDs and write ror_affiliations.json for review.

Reads the release folder's authors.json. An institution text found in `manual` is used as a whole. Otherwise it is split
on ';', ' and ' and ',' when it names several institutions, and each part is sent to ROR's affiliation matcher
(https://api.ror.org/v2/organizations?affiliation=...). Only matches ROR marks `chosen` are kept;
anything else is listed under `unmatched` for a person to resolve (add it to `manual` and rerun). Texts split on the
word "and" are listed under `split_on_and`: if one is a single institution ("... and Neck Surgery"), add the whole
text to `manual`.
Responses are cached in --cache-dir. stage2.py reads the reviewed file from the release folder.

    python -I ror_lookup.py --release DIR --cache-dir DIR
"""

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import add_release_arg, slug  # noqa: E402


def institutions(authors_json):
    return sorted(
        {
            str(a["institution"]).strip()
            for a in json.loads(authors_json.read_text())["authors"]
            if str(a.get("institution") or "").strip()
        }
    )


def parts_of(cell):
    parts = [p.strip() for p in re.split(r";|\band\b", cell) if p.strip()]
    if (
        len(parts) == 1 and cell.count(",") >= 2
    ):  # "University of Toronto, Sinai Health, Hennick ..."
        parts = [p.strip() for p in cell.split(",") if p.strip()]
    return parts


def ror_match(name, cache_dir):
    cached = cache_dir / f"{slug(name)}.json"
    if cached.exists():
        data = json.loads(cached.read_text())
    else:
        url = "https://api.ror.org/v2/organizations?affiliation=" + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.loads(r.read())
        cached.write_text(json.dumps(data))
    for item in data.get("items", []):
        if item.get("chosen"):
            org = item["organization"]
            display = next(
                (n["value"] for n in org.get("names", []) if "ror_display" in n.get("types", [])),
                "",
            )
            return {"ror": org["id"], "name": display, "score": item.get("score")}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_release_arg(ap)
    ap.add_argument("--cache-dir", type=Path, required=True)
    a = ap.parse_args()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    path = a.release / "ror_affiliations.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    manual = previous.get("manual", {})
    mapping, unmatched, split_on_and = {}, [], []
    for cell in institutions(a.release / "authors.json"):
        if manual.get(cell):  # the whole text resolved by hand: one organization or a list
            mapping[cell] = manual[cell] if isinstance(manual[cell], list) else [manual[cell]]
            continue
        parts = parts_of(cell)
        if len(parts) > 1 and re.search(r"\band\b", cell):
            split_on_and.append(cell)
        orgs = []
        for part in parts:
            m = manual.get(part) or ror_match(part, a.cache_dir)
            if m:
                orgs.append(m)
            else:
                unmatched.append(part)
        mapping[cell] = orgs
    out = {
        "_about": "authors.json institution -> ROR organizations (ror_lookup.py; ROR 'chosen' matches only, plus `manual`). Review before use.",
        **{
            k: v for k, v in previous.items() if k.startswith("_") and k != "_about"
        },  # reviewer notes
        "manual": manual,
        "mapping": mapping,
        "unmatched": sorted(set(unmatched)),
        "split_on_and": split_on_and,
    }
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    for cell, orgs in mapping.items():
        print(
            f"{cell!r:75} -> "
            + ("; ".join(f"{o['name']} {o['ror'].rsplit('/', 1)[-1]}" for o in orgs) or "NONE")
        )
    print("unmatched:", out["unmatched"])
    print("split on 'and' (check each is really several institutions):", out["split_on_and"])


if __name__ == "__main__":
    main()
