"""Umbrella crate for one release: links the dataset crates and stages the deposit folder.

Reads the release folder's umbrella.json (release-level text), each part's ro-crate-metadata.json from stage 2
(--out), and each part's manifest.tsv and recordings_by_task.tsv from stage 1 (--stage1, by default the outputs
stored in <release>/stage1/), and writes <deposit_dir>/ro-crate-metadata.json plus one folder per part with that
part's crate files:

    <deposit_dir>/ro-crate-metadata.json              umbrella
    <deposit_dir>/<part>/ro-crate-metadata.json       dataset crate (as written by stage 2)
    <deposit_dir>/<part>/manifest.tsv, ...            files the dataset crate describes

The umbrella graph carries a copy of each part's root entity (hasPart emptied, `ro-crate-metadata`
pointing at the part's file in the deposit), the shared authors, and the release root.

    python -I umbrella.py --release DIR --out DIR --deposit DIR [--stage1 DIR] [--fairscape-models DIR]
        [--datasheets FAIRSCAPE_ARTIFACTS [--no-review] [--fairscape-cli FAIRSCAPE_CLI]]

--datasheets runs `fairscape-artifacts all --network` on the umbrella and every part and adds its outputs
(ro-crate-datasheet.html, ro-crate-preview.html, ro-crate-evidence-graph.html/.json, ai-ready-review.html,
ai-ready-presentation.json) to the deposit. --fairscape-cli also runs `fairscape-cli build datasheet` and keeps
only its ro-crate-linkml.yaml. --no-review leaves out the AI-Ready review (ai-ready-review.html,
ai-ready-presentation.json and the datasheet's AI-Ready section); it then needs no network. Run it only once
the crate text is final: the datasheets
render that text. Each build runs on a scratch copy, and only the new files are copied back, so the crate files in
the deposit are exactly what stages 1-2 and this script wrote. A crate that fails validation, or a staged file
whose SHA-256 differs from its entity in the crate, stops the run before the deposit folder is touched. The build
record (versions of Python, packages, fairscape-artifacts, the AIreadiness-grader and fairscape-cli, and how the
run ended) goes to <out>/umbrella_build_record.json, outside the deposit.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    add_release_arg,
    import_fairscape_models,
    load_config,
    write_build_record,
)
from stage1 import read_manifest  # noqa: E402
from stage2 import UMBRELLA_PLACEHOLDER, fill, placeholders_left  # noqa: E402

ROOT_TYPE = ["Dataset", "https://w3id.org/EVI#ROCrate"]
# files of each part besides its ro-crate-metadata.json, staged from stage 1's outputs
STAGE1_FILES = ["manifest.tsv", "recordings_by_task.tsv"]


# fairscape-artifacts `all`: datasheet, entity preview, evidence graph and AI-Ready review (automated estimate).
ARTIFACT_FILES = [
    "ro-crate-datasheet.html",
    "ro-crate-preview.html",
    "ro-crate-evidence-graph.html",
    "ro-crate-evidence-graph.json",
    "ai-ready-review.html",
    "ai-ready-presentation.json",
]
# fairscape-cli `build datasheet`, kept only for the LinkML schema; its HTML datasheet and presence-only ai_ready_score.json are dropped.
CLI_FILES = ["ro-crate-linkml.yaml"]


REVIEW_FILES = ["ai-ready-review.html", "ai-ready-presentation.json"]


def build_datasheets(artifacts, fairscape_cli, deposit, part_names, review=True):
    """Build the human-readable files on a copy of the deposit; copy back only those outputs.

    fairscape-artifacts runs on the umbrella first and then on each part: the umbrella run also writes the parts'
    preview pages (linked to the umbrella datasheet), and each part's own run replaces them with pages linked to the
    part's datasheet. --network lets the AI-Ready estimate check that DOIs and links resolve; without the review
    (review=False) nothing needs the network.
    """
    expected = [f for f in ARTIFACT_FILES if review or f not in REVIEW_FILES]
    command = ["--network", "-q"] if review else ["--no-review", "-q"]
    with tempfile.TemporaryDirectory(dir=deposit.parent) as tmp:
        work = Path(tmp) / "deposit"
        shutil.copytree(deposit, work)
        folders = [work] + [work / n for n in part_names]
        if fairscape_cli:
            for folder in folders:
                r = subprocess.run(
                    [fairscape_cli, "build", "datasheet", "."],
                    cwd=folder,
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    sys.exit(
                        f"fairscape-cli build datasheet failed in {folder.name}: {r.stderr[-500:]}"
                    )
        for folder in folders:
            for attempt in range(3):
                r = subprocess.run(
                    [artifacts, "all", str(folder), *command],
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    sys.exit(f"fairscape-artifacts all failed in {folder.name}: {r.stderr[-500:]}")
                failed = (
                    []
                    if folder == work or not review
                    else failed_pid_checks(folder / "ai-ready-presentation.json")
                )
                if not failed:
                    break
                print(f"{folder.name}: DOI checks failed ({'; '.join(failed)}); running again")
            else:
                sys.exit(
                    f"{folder.name}: DOI checks still failing after 3 runs ({'; '.join(failed)}); not copying a review "
                    "that would show a FAIRness gate failure caused by the network"
                )
        for folder in folders:
            for f in expected + (CLI_FILES if fairscape_cli else []):
                if (folder / f).exists():
                    shutil.copy2(folder / f, deposit / folder.relative_to(work) / f)
                elif f in expected and not (
                    folder == work and f == "ro-crate-preview.html"
                ):  # the umbrella has none
                    sys.exit(f"fairscape-artifacts wrote no {f} in {folder.name}")


PID_CHECKS = ("Identifier resolves", "Descriptive metadata fetchable via PID alone")


def failed_pid_checks(presentation):
    """Network checks on the crate's DOI that came back false or inconclusive in the AI-Ready presentation.

    A DOI lookup that fails transiently scores criterion 0.b at 0, and the review then shows a FAIRness gate failure
    caused by the network alone (seen once in the v4 build; a rerun fetched it fine). The umbrella is skipped: it has no
    DOI until its deposit exists.
    """
    p = json.loads(presentation.read_text())
    return [
        f"{c['id']}: {e['label']}"
        for s in p["sections"]
        for c in s["criteria"]
        for e in c.get("evidence", [])
        if e.get("label") in PID_CHECKS and e.get("value") is not True
    ]


def is_staged_deposit(folder, umbrella_name):
    """True when folder holds an umbrella crate for this release (an earlier run's deposit), so it may be replaced.

    The deposit folder carries only files to publish, so it is recognized by its own ro-crate-metadata.json.
    """
    try:
        graph = json.loads((folder / "ro-crate-metadata.json").read_text())["@graph"]
    except (OSError, ValueError, KeyError):
        return False
    return any(e.get("@type") == ROOT_TYPE and e.get("name") == umbrella_name for e in graph)


def stage1_file(folder, name):
    """Bytes of one stage-1 output (manifest.tsv may be stored gzipped), or None when the part has none."""
    if name == "manifest.tsv":
        return read_manifest(folder)
    return (folder / name).read_bytes() if (folder / name).exists() else None


def part_root(graph, root_id):
    return next(e for e in graph if e["@id"] == root_id)


def shared(values, key):
    """One value if every part agrees, else the distinct values in part order."""
    distinct = []
    for v in values:
        for x in v if isinstance(v, list) else [v]:
            if x not in distinct:
                distinct.append(x)
    return distinct[0] if len(distinct) == 1 else distinct


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_release_arg(ap)
    ap.add_argument(
        "--out", required=True, type=Path, metavar="DIR", help="the work folder stage 2 wrote to"
    )
    ap.add_argument(
        "--stage1",
        type=Path,
        metavar="DIR",
        help="folder with stage 1's <crate>/manifest.tsv[.gz] and recordings_by_task.tsv (default: the outputs "
        "stored in the release folder, <release>/stage1); pass stage 1's --out after rebuilding stage 1",
    )
    ap.add_argument(
        "--deposit",
        required=True,
        type=Path,
        metavar="DIR",
        help="deposit folder to (re)write; must be new or made by an earlier run",
    )
    ap.add_argument(
        "--fairscape-models",
        type=Path,
        metavar="DIR",
        help="unpacked fairscape-models to use instead of the installed one",
    )
    ap.add_argument(
        "--datasheets",
        metavar="FAIRSCAPE_ARTIFACTS",
        help="path to fairscape-artifacts; build datasheets, previews, evidence graphs and reviews (final text only)",
    )
    ap.add_argument(
        "--no-review",
        action="store_true",
        help="with --datasheets: leave out the AI-Ready review (no grader run, no network)",
    )
    ap.add_argument(
        "--fairscape-cli",
        metavar="FAIRSCAPE_CLI",
        help="with --datasheets: also keep fairscape-cli's ro-crate-linkml.yaml",
    )
    a = ap.parse_args()
    if a.fairscape_cli and not a.datasheets:
        ap.error("--fairscape-cli is only used with --datasheets")
    if a.no_review and not a.datasheets:
        ap.error("--no-review is only used with --datasheets")
    cfg = load_config(a.release)
    stage1 = a.stage1 or Path(a.release) / "stage1"
    u = json.loads((cfg["release_dir"] / "umbrella.json").read_text())
    umbrella_id = cfg.get("umbrella_id") or UMBRELLA_PLACEHOLDER
    out = a.out
    deposit = a.deposit

    missing = [n for n in u["parts"] if not (out / n / "ro-crate-metadata.json").is_file()]
    if missing:
        sys.exit(
            f"no stage-2 crate in {out} for {', '.join(missing)}; "
            "run stage2.py for every part crate with the same --out first"
        )

    parts, contextual = [], {}
    staged, mismatched = {}, []
    for name in u["parts"]:
        c = cfg["crates"][name]
        graph = json.loads((out / name / "ro-crate-metadata.json").read_text())["@graph"]
        root = part_root(graph, c["id_prefix"])
        parts.append((name, root))
        # each staged file must be the one the crate describes (same SHA-256 as its entity)
        for f in STAGE1_FILES:
            data = stage1_file(stage1 / name, f)
            entity = next((e for e in graph if e.get("name") == f and e.get("sha256")), None)
            if data is None and entity is None:
                continue
            if (
                data is None
                or entity is None
                or hashlib.sha256(data).hexdigest() != entity["sha256"]
            ):
                mismatched.append(f"{name}/{f}")
            staged[(name, f)] = data
        for e in graph:
            if e.get("@type") == "Person" and e["@id"] in {
                x["@id"] for x in root.get("author", [])
            }:
                contextual.setdefault(e["@id"], e)
        people_orgs = {
            ref["@id"]
            for e in contextual.values()
            for ref in [e.get("affiliation")] + e.get("worksFor", [])
            if isinstance(ref, dict)
        }
        for e in graph:
            if e.get("@type") == "Organization" and e["@id"] in people_orgs:
                contextual.setdefault(e["@id"], e)

    root = {"@id": umbrella_id, "@type": ROOT_TYPE}
    for k in (
        "name",
        "description",
        "keywords",
        "version",
        "license",
        "conditionsOfAccess",
        "publisher",
        "contactEmail",
    ):
        if u.get(k) is not None:
            root[k] = u[k]
    if u.get("datePublished"):
        root["datePublished"] = u["datePublished"]
    if cfg.get("umbrella_id"):
        root["identifier"] = cfg["umbrella_id"]
    root["project_name"] = u["project_name"]
    root["organization_name"] = u["organization_name"]
    for k in u["copy_from_parts"]:
        root[k] = shared([r.get(k) for _, r in parts if r.get(k) is not None], k)
    authors = [r["author"] for _, r in parts]
    if any(x != authors[0] for x in authors):
        sys.exit("the parts list different authors; the umbrella needs one author list")
    root["author"] = authors[0]

    part_entities = []
    for name, r in parts:
        e = {k: v for k, v in r.items() if k != "hasPart"}
        e["hasPart"] = []
        e["ro-crate-metadata"] = f"{name}/ro-crate-metadata.json"
        e["isPartOf"] = [{"@id": umbrella_id, "name": u["name"]}] + [
            x
            for x in r.get("isPartOf", [])
            if x.get("@id") != UMBRELLA_PLACEHOLDER and x.get("@id") != umbrella_id
        ]
        part_entities.append(e)
    root["hasPart"] = [{"@id": e["@id"]} for e in part_entities]

    descriptor = {
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "conformsTo": {"@id": "https://w3id.org/ro/crate/1.2"},
        "about": {"@id": umbrella_id},
    }
    graph = [descriptor, root] + part_entities + list(contextual.values())
    graph = fill(graph, {UMBRELLA_PLACEHOLDER: cfg.get("umbrella_id")})

    import_fairscape_models(a.fairscape_models)
    from fairscape_models.fairscape_base import DEFAULT_CONTEXT
    from fairscape_models.rocrate import ROCrateV1_2

    doc = {"@context": DEFAULT_CONTEXT, "@graph": graph}
    errors = []
    try:
        ROCrateV1_2.model_validate(json.loads(json.dumps(doc)))
    except Exception as ex:  # pydantic ValidationError
        errors = [line for line in str(ex).splitlines() if line.strip()][:30]

    print(f"stage-1 files from {stage1}")
    if errors or mismatched:
        for line in errors[:12]:
            print("  " + line)
        for m in mismatched:
            print(
                f"  {m}: missing, or not the file its crate entity describes (rerun stage 2 on these outputs)"
            )
        write_build_record(
            out / "umbrella_build_record.json",
            "umbrella",
            vars(a),
            tools=tools(a),
            status=f"stopped: {len(errors)} validation errors, {len(mismatched)} staged-file mismatches; "
            "deposit not touched",
        )
        return 1

    if deposit.exists():
        if not is_staged_deposit(deposit, u["name"]):
            sys.exit(
                f"{deposit} exists and is not an umbrella deposit for {u['name']!r}; not replacing it"
            )
        shutil.rmtree(deposit)  # staging copy only: rebuilt from stage 2 outputs every run
    deposit.mkdir(parents=True)
    (deposit / "ro-crate-metadata.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    )
    copied = 0
    for name, _ in parts:
        (deposit / name).mkdir()
        shutil.copy2(
            out / name / "ro-crate-metadata.json", deposit / name / "ro-crate-metadata.json"
        )
        copied += 1
        for f in STAGE1_FILES:
            if staged.get((name, f)) is not None:
                (deposit / name / f).write_bytes(staged[(name, f)])
                copied += 1
    left = placeholders_left(graph, [UMBRELLA_PLACEHOLDER])
    for name, _ in parts:
        left_part = placeholders_left(
            json.loads((deposit / name / "ro-crate-metadata.json").read_text()),
            [UMBRELLA_PLACEHOLDER],
        )
        for k, n in left_part.items():
            left[k] = left.get(k, 0) + n
    print(
        f"umbrella: {len(graph)} entities, {len(part_entities)} parts, {len(contextual)} people, {copied} part files staged in {deposit}; "
        f"placeholders left {left}"
    )
    status = "crates staged"
    if a.datasheets:
        try:
            build_datasheets(
                a.datasheets,
                a.fairscape_cli,
                deposit,
                [n for n, _ in parts],
                review=not a.no_review,
            )
        except SystemExit as stop:
            write_build_record(
                out / "umbrella_build_record.json",
                "umbrella",
                vars(a),
                tools=tools(a),
                status=f"crates staged; datasheets failed: {stop.code}",
            )
            raise
        print("datasheets built for", len(parts), "parts and the umbrella")
        status = "crates staged; datasheets built" + (
            " without AI-Ready review" if a.no_review else ""
        )
    write_build_record(
        out / "umbrella_build_record.json", "umbrella", vars(a), tools=tools(a), status=status
    )
    return 0


def tools(a):
    """Command-line tools for the build record: (executable, package whose version is recorded)."""
    return {
        "fairscape-artifacts": (a.datasheets, "fairscape-artifacts"),
        # installed with fairscape-artifacts; not run with --no-review
        "AIreadiness-grader": (None if a.no_review else a.datasheets, "aireadiness-grader"),
        "fairscape-cli": (a.fairscape_cli, "fairscape-cli"),
    }


if __name__ == "__main__":
    sys.exit(main())
