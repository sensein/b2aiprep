"""Stage 2 of the release RO-Crate builder: the root Dataset from the crate text, then the full crate.

Reads stage 1's entities.json for one crate (from --stage1 DIR, by default the outputs stored in the
release folder, <release>/stage1/<crate>/) and, from the release folder, the crate's text
(crate_text/<crate>.json: one value per field), the authors (authors.json), the ROR map and the MeSH
labels, and writes <out>/<crate>/ro-crate-metadata.json, stage2_report.json and stage2_build_record.json.

- Root @id = the crate's id_prefix; ROOT_CRATE_ID in stage 1 entities becomes that id.
- `author` = one Person per authors.json entry, in its order (name, ORCID, department and
  institution). An author who is also a provenance agent (same ORCID) is one entity: the author's name
  parts and affiliation are added to the agent's entry.
- `citation` and `citeAs`: a citation must name the authors its DOI's record names. Where the host publishes
  a citation (PhysioNet), the crate text holds its citation and BibTeX verbatim and they are used as they are.
  Otherwise `citation` is the crate text's wording with `{authors}` filled from authors.json (APA 7: first 19
  names, "...", the last) and `citeAs` is BibTeX generated from authors.json. Either way, year, version and DOI
  are checked against the root fields. The crate's `author` list is always authors.json.
- UMBRELLA_CRATE_ID and CRATE_DEPOSIT_URL are filled from release.json (`umbrella_id`,
  `deposit_url`) when set; otherwise they stay as placeholders and the report lists them.

    python -I stage2.py <crate> --release DIR --out DIR [--stage1 DIR] [--fairscape-models DIR]
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    add_release_arg,
    import_fairscape_models,
    load_config,
    slug,
    write_build_record,
)
from stage1 import DEPOSIT_PLACEHOLDER, ROOT_PLACEHOLDER, stored_dir  # noqa: E402

UMBRELLA_PLACEHOLDER = "UMBRELLA_CRATE_ID"
PENDING = re.compile(r"^\s*\(open question\)\s*$", re.I)
CONTEXTUAL_TYPES = {"Person", "Organization", "DefinedTerm"}
# crate-text fields the builder writes itself (from authors.json); their text in crate_text is not used
GENERATED_FIELDS = {"author"}


def authors(path, ror_map=None):
    """Person entities (and their ROR Organizations) from authors.json, in its order.

    Each entry: given_name, family_name, orcid, department, institution (null when not known; blank
    text counts as not known).
    """
    people, orgs = [], {}
    for w in json.loads(Path(path).read_text())["authors"]:
        given, family, dept, inst = (
            (str(w.get(k)).strip() or None) if w.get(k) is not None else None
            for k in ("given_name", "family_name", "department", "institution")
        )
        if given is None and family is None:
            continue
        name = " ".join(x for x in (given, family) if x is not None)
        orcid = str(w.get("orcid") or "").strip()
        orcid = (
            f"https://orcid.org/{orcid}"
            if re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid)
            else None
        )
        affiliation = ", ".join(x for x in (dept, inst) if x is not None)
        p = {
            "@id": orcid or f"ark:59853/b2ai-voice-person-{slug(name)}",
            "@type": "Person",
            "name": name,
        }
        if given is not None:
            p["givenName"] = given
        if family is not None:
            p["familyName"] = family
        if orcid:
            p["identifier"] = orcid
        matched = (ror_map or {}).get(inst or "", [])
        if matched:  # ROR-identified institutions; the department stays as text
            for o in matched:
                orgs.setdefault(
                    o["ror"],
                    {
                        "@id": o["ror"],
                        "@type": "Organization",
                        "name": o["name"],
                        "identifier": o["ror"],
                    },
                )
            p["affiliation"] = {"@id": matched[0]["ror"]}
            if len(matched) > 1:
                p["worksFor"] = [{"@id": o["ror"]} for o in matched]
            if dept is not None:
                p["department"] = dept
        elif affiliation:
            p["affiliation"] = affiliation
        people.append(p)
    return people, list(orgs.values())


MESH_TERM = re.compile(r"([^;:]+?)\s*\((D\d{6})\)")


def mesh_terms(about, cache_dir, problems):
    """'MeSH: Voice (D014831); ...' -> DefinedTerm entities, each label checked against the stored NLM label (mesh/<code>.json)."""
    terms = []
    for name, code in MESH_TERM.findall(about):
        name = name.strip()
        cached = Path(cache_dir) / f"{code}.json" if cache_dir else None
        if cached and cached.exists():
            labels = json.loads(cached.read_text())
            if name not in labels:
                problems.append(f"MeSH {code}: crate text says {name!r}, NLM says {labels}")
        else:
            problems.append(
                f"MeSH {code}: no stored NLM label to check {name!r} against (run fetch_mesh_labels.py)"
            )
        terms.append(
            {
                "@id": f"http://id.nlm.nih.gov/mesh/{code}",
                "@type": "DefinedTerm",
                "name": name,
                "termCode": code,
                "inDefinedTermSet": {"@id": "http://id.nlm.nih.gov/mesh"},
            }
        )
    return terms


def initials(given):
    """APA initials: "Yael E." -> "Y. E.", "Jean-Christophe" -> "J.-C."."""
    return " ".join(
        "-".join(f"{part[0]}." for part in word.split("-") if part)
        for word in given.replace(".", " ").split()
    )


def apa_authors(people):
    """Author list in APA 7 form, authors.json order: up to 20 names in full, else the first 19, "...", the last."""
    names = [
        (
            f"{p['familyName']}, {initials(p['givenName'])}"
            if p.get("familyName") and p.get("givenName")
            else p.get("familyName") or p["name"]
        )
        for p in people
    ]
    if len(names) <= 1:
        return "".join(names)
    if len(names) <= 20:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return ", ".join(names[:19]) + ", ... " + names[-1]


def fill_citation(value, root, people, problems):
    """Fill {authors} in the crate text's citation(s) and check year, version and DOI against the root fields."""
    one = isinstance(value, str)
    out = []
    for text in [value] if one else value:
        text = text.replace("{authors}", apa_authors(people))
        year = str(root.get("datePublished") or "")[:4]
        version = root.get("version")
        doi = str(root.get("identifier") or "").replace("https://doi.org/", "")
        for label, value, part in (
            ("year", year, f"({year})"),
            ("version", version, f"(version {version})"),
            ("DOI", doi, doi),
        ):
            if not value:
                problems.append(f"citation: the root has no {label} to check it against")
            elif part not in text:
                problems.append(f"citation: no {label} {part!r} (from the root fields)")
        out.append(text)
    return out[0] if one else out


def bibtex(root, people):
    """A BibTeX entry for the dataset, authors in workbook order as 'Family, Given' (rubric 1.d reads citeAs)."""
    names = [
        (
            f"{p['familyName']}, {p['givenName']}"
            if p.get("familyName") and p.get("givenName")
            else p["name"]
        )
        for p in people
    ]
    doi = str(root.get("identifier", "")).replace("https://doi.org/", "")
    fields = [
        ("author", " and ".join(names)),
        ("title", root.get("name")),
        ("version", root.get("version")),
        ("publisher", str(root.get("publisher") or "").split(" (http")[0] or None),
        ("year", str(root.get("datePublished", ""))[:4]),
        ("doi", doi),
        ("url", root.get("url")),
    ]
    key = f"{slug(root.get('name', 'dataset'))[:40].rstrip('-')}-{root.get('version', '')}".replace(
        "-", "_"
    )
    return "@misc{" + key + ",\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in fields if v) + "\n}"


def fill(obj, mapping):
    """Replace placeholder strings (whole values or URL prefixes) everywhere in a JSON-like object."""
    if isinstance(obj, dict):
        return {k: fill(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill(v, mapping) for v in obj]
    if isinstance(obj, str):
        for ph, value in mapping.items():
            if value is not None and (obj == ph or obj.startswith(ph + "/")):
                rest = obj[len(ph) :]
                return (
                    rest.lstrip("/") if value == "" else value + rest
                )  # "" = path relative to the crate file
    return obj


def placeholders_left(obj, names, found=None):
    found = found if found is not None else {}
    if isinstance(obj, dict):
        for v in obj.values():
            placeholders_left(v, names, found)
    elif isinstance(obj, list):
        for v in obj:
            placeholders_left(v, names, found)
    elif isinstance(obj, str):
        for n in names:
            if obj == n or obj.startswith(n + "/"):
                found[n] = found.get(n, 0) + 1
    return found


def merge_people(entities, people):
    """Add each author's name parts and affiliation to an existing entity with the same @id (a provenance agent).

    Fields the entity already has are kept; returns the authors that are not in entities yet.
    """
    by_id = {e["@id"]: e for e in entities}
    new = []
    for p in people:
        e = by_id.get(p["@id"])
        if e is None:
            new.append(p)
            continue
        for k, v in p.items():
            e.setdefault(k, v)
    return new


def build(cfg, crate, models_dir, stage1_dir):
    c = cfg["crates"][crate]
    out = Path(cfg["out_dir"]) / crate
    src = Path(stage1_dir) / crate / "entities.json"
    if not src.exists():
        sys.exit(f"no stage-1 entities for {crate}: {src}")
    print(f"{crate}: stage-1 entities from {src}")
    entities = json.loads(src.read_text())
    text_file = cfg["release_dir"] / "crate_text" / f"{crate}.json"
    if not text_file.exists():
        sys.exit(f"no crate text for {crate}: {text_file}")
    text = json.loads(text_file.read_text())
    root_id = c["id_prefix"]

    root = {"@id": root_id, "@type": ["Dataset", "https://w3id.org/EVI#ROCrate"]}
    skipped, pending = [], []
    for key, v in text.items():
        if key in GENERATED_FIELDS:
            continue
        if v is None or v == "":
            skipped.append(key)
            continue
        if isinstance(v, str) and PENDING.match(
            v
        ):  # a value still waiting on someone: left out of the crate
            pending.append(key)
            continue
        root[key] = v

    problems = []
    terms = mesh_terms(root.get("about", ""), cfg["release_dir"] / "mesh", problems)
    if terms:
        root["about"] = [{"@id": t["@id"]} for t in terms]

    ror_file = cfg["release_dir"] / "ror_affiliations.json"
    ror_map = json.loads(ror_file.read_text())["mapping"] if ror_file.exists() else {}
    people, orgs = authors(cfg["release_dir"] / "authors.json", ror_map)
    root["author"] = [{"@id": p["@id"]} for p in people]
    if root.get("citeAs"):  # the host's BibTeX, from the crate text
        doi = str(root.get("identifier", "")).replace("https://doi.org/", "")
        if doi and doi not in root["citeAs"]:
            problems.append(f"citeAs: no DOI {doi!r} (from the root fields)")
    else:
        root["citeAs"] = bibtex(root, people)
    if root.get("citation"):
        root["citation"] = fill_citation(root["citation"], root, people, problems)
    by_key = {
        k: e["@id"]
        for k in cfg["provenance"].get("root_is_based_on", [])
        for e in entities
        if e["@id"].endswith(f"-unreleased-{k}")
    }
    if by_key:
        root["isBasedOn"] = [{"@id": i} for i in by_key.values()]
    entities += merge_people(entities, people)
    known = {e["@id"] for e in entities}
    entities += [x for x in orgs + terms if x["@id"] not in known]
    root["hasPart"] = [
        {"@id": e["@id"]}
        for e in entities
        if (e["@type"] if isinstance(e["@type"], str) else e["@type"][-1]) not in CONTEXTUAL_TYPES
    ]

    descriptor = {
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "conformsTo": {"@id": "https://w3id.org/ro/crate/1.2"},
        "about": {"@id": root_id},
    }
    mapping = {
        ROOT_PLACEHOLDER: root_id,
        UMBRELLA_PLACEHOLDER: cfg.get("umbrella_id"),
        DEPOSIT_PLACEHOLDER: cfg.get("deposit_url"),
    }
    umbrella_name = json.loads((cfg["release_dir"] / "umbrella.json").read_text()).get("name")
    for ref in root.get("isPartOf", []):
        if ref.get("@id") == UMBRELLA_PLACEHOLDER and umbrella_name:
            ref["name"] = umbrella_name
    graph = fill([descriptor, root] + entities, mapping)

    import_fairscape_models(models_dir)
    from fairscape_models.fairscape_base import DEFAULT_CONTEXT
    from fairscape_models.rocrate import ROCrateV1_2

    crate_doc = {"@context": DEFAULT_CONTEXT, "@graph": graph}
    errors = []
    try:
        ROCrateV1_2.model_validate(
            json.loads(json.dumps(crate_doc))
        )  # the validator rewrites @graph in place
    except Exception as ex:  # pydantic ValidationError: report, still write the file for review
        errors = [line for line in str(ex).splitlines() if line.strip()][:40]
    ids = [e["@id"] for e in graph]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    dangling = sorted(
        {
            ref["@id"]
            for e in graph
            for k, v in e.items()
            if k != "@id"
            for ref in (v if isinstance(v, list) else [v])
            if isinstance(ref, dict)
            and set(ref) <= {"@id", "name"}
            and "@id" in ref
            and ref["@id"] not in set(ids)
            and not re.match(r"https?://", ref["@id"])
        }
    )

    out.mkdir(parents=True, exist_ok=True)
    (out / "ro-crate-metadata.json").write_text(
        json.dumps(crate_doc, indent=1, ensure_ascii=False) + "\n"
    )
    report = {
        "crate": crate,
        "root_id": root_id,
        "graph_entities": len(graph),
        "authors": len(people),
        "authors_with_orcid": sum(1 for p in people if "identifier" in p),
        "fields_not_set": skipped,
        "fields_pending": pending,
        "mesh_terms": len(terms),
        "problems": problems,
        "placeholders_left": placeholders_left(graph, mapping),
        "duplicate_ids": dupes,
        "dangling_local_refs": dangling,
        "validation_errors": errors,
    }
    (out / "stage2_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("crate")
    add_release_arg(ap)
    ap.add_argument(
        "--out",
        required=True,
        type=Path,
        metavar="DIR",
        help="work folder; writes DIR/<crate>/ro-crate-metadata.json",
    )
    ap.add_argument(
        "--stage1",
        type=Path,
        metavar="DIR",
        help="folder with stage 1's <crate>/entities.json (default: the outputs stored in the release "
        "folder, <release>/stage1); pass stage 1's --out after rebuilding stage 1",
    )
    ap.add_argument(
        "--fairscape-models",
        type=Path,
        metavar="DIR",
        help="unpacked fairscape-models to use instead of the installed one",
    )
    a = ap.parse_args()
    cfg = load_config(a.release)
    if a.crate not in cfg["crates"]:
        sys.exit(f"unknown crate {a.crate}")
    cfg["out_dir"] = a.out
    r = build(cfg, a.crate, a.fairscape_models, a.stage1 or stored_dir(a.release, a.crate).parent)
    write_build_record(a.out / a.crate / "stage2_build_record.json", "stage2", vars(a))
    print(
        f"{a.crate}: {r['graph_entities']} entities, {r['authors']} authors ({r['authors_with_orcid']} with ORCID), "
        f"placeholders left {r['placeholders_left']}, duplicate ids {len(r['duplicate_ids'])}, "
        f"pending fields {r['fields_pending']}, dangling refs {len(r['dangling_local_refs'])}, MeSH terms {r['mesh_terms']}, validation errors {len(r['validation_errors'])}"
    )
    for line in r["validation_errors"][:12]:
        print("  " + line)
    for line in r["problems"]:
        print("  " + line)
    return 1 if r["validation_errors"] or r["duplicate_ids"] or r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
