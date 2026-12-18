"""Write two public inputs of the release RO-Crate builder from internal files (see ../INPUTS.md).

Its inputs are not public: the review file (per field: question, evidence, notes and the value for each
crate) and the consortium's author workbook (which holds e-mail addresses). It reads only the values and
five author columns, and writes into a release folder (releases/<version>/):

  crate_text/<crate>.json  the reviewed crate text of one crate: field -> value, every field in order, null where
                           not set (no questions, evidence or notes)
  authors.json     authors in published order: given/family name, ORCID, department, institution (never e-mail)

Run after every change to the review file or the author workbook, then rebuild the crates. A crate text
that already has `citeAs` (a host's citation and BibTeX, copied by hand from the host's page) keeps its
`citation` and `citeAs`.

    python -I extract_release_inputs.py --answers REVIEW.json --authors-xlsx AUTHORS.xlsx --release DIR

REVIEW.json: {"fields": [{"key": <crate field>, "answers": {"AR"|"PR"|"AC"|"PC": value}}, ...]}, in crate order.
AUTHORS.xlsx: first sheet, header row with "First Name", "Last Name", "Department", "University/Institution",
"ORCID ID"; one author per row in published order. Needs openpyxl.
"""

import argparse
import json
import re
from pathlib import Path

AUTHOR_PART = re.compile(r"^.*? \((?=\d{4}\)\.)")  # "Name, A., ... Name, B. (" before "(YYYY)."
ORCID = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")
CRATES = {
    "AR": "adult_registered",
    "PR": "pediatric_registered",
    "AC": "adult_controlled",
    "PC": "pediatric_controlled",
}
AUTHOR_COLUMNS = {
    "First Name": "given_name",
    "Last Name": "family_name",
    "Department": "department",
    "University/Institution": "institution",
    "ORCID ID": "orcid",
}


def crate_text(answers):
    """crate -> {field: value} in the answers file's field order."""
    fields = json.loads(Path(answers).read_text())["fields"]
    out = {
        crate: {f["key"]: f["answers"].get(code) for f in fields} for code, crate in CRATES.items()
    }
    for (
        text
    ) in out.values():  # stage 2 writes the author list (from authors.json) into the citation
        if isinstance(text.get("citation"), str):
            text["citation"] = AUTHOR_PART.sub("{authors} (", text["citation"], count=1)
    return out


def authors(xlsx):
    """Only the five columns above are read; a cell that is empty stays null, anything else is kept stripped."""
    import openpyxl

    rows = openpyxl.load_workbook(xlsx, read_only=True).active.iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    out = []
    for r in rows:
        w = {AUTHOR_COLUMNS[k]: v for k, v in zip(header, r) if k in AUTHOR_COLUMNS}
        if not (w.get("given_name") or w.get("family_name")):
            continue
        a = {
            k: (str(w[k]).strip() if w.get(k) else None)
            for k in ("given_name", "family_name", "department", "institution")
        }
        orcid = str(w.get("orcid") or "").strip()
        a["orcid"] = orcid if ORCID.fullmatch(orcid) else None
        out.append(a)
    return {
        "about": "Authors in published order. institution is the text matched to ROR in ror_affiliations.json. "
        "Read by stage2.py and ror_lookup.py.",
        "authors": out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--answers", required=True, type=Path)
    ap.add_argument("--authors-xlsx", required=True, type=Path)
    ap.add_argument("--release", required=True, type=Path)
    a = ap.parse_args()
    t, p = crate_text(a.answers), authors(a.authors_xlsx)
    (a.release / "crate_text").mkdir(exist_ok=True)
    for crate, text in t.items():
        path = a.release / "crate_text" / f"{crate}.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        if old.get("citeAs"):  # a host's citation and BibTeX, copied by hand: kept as they are
            kept = {"citation": old.get("citation"), "citeAs": old["citeAs"]}
            merged = {}
            for key, value in text.items():
                if key == "citation":  # host values go where the citation sits
                    merged.update(kept)
                elif key != "citeAs":
                    merged[key] = value
            for (
                key,
                value,
            ) in kept.items():  # the review file has no citation field: keep them anyway
                merged.setdefault(key, value)
            text = merged
        path.write_text(json.dumps(text, indent=1, ensure_ascii=False) + "\n")
    (a.release / "authors.json").write_text(json.dumps(p, indent=1, ensure_ascii=False) + "\n")
    print(
        f"crate_text/: {len(t)} crates, {len(next(iter(t.values())))} fields each; authors.json: {len(p['authors'])} authors, "
        f"{sum(1 for x in p['authors'] if x['orcid'])} with ORCID"
    )


if __name__ == "__main__":
    main()
