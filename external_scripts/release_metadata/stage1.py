"""Stage 1 of the release RO-Crate builder: everything that does not depend on the crate text.

For one crate (adult/pediatric x registered/controlled) it writes, under <out>/<crate>/:
  manifest.tsv           every released file: path, size, SHA-256, MD5, host URL (and Synapse id.version)
  recordings_by_task.tsv controlled crates only: recordings and participants per task
  entities.json          Dataset, Schema and Software entities (fairscape-models 1.2.6 shapes)
  report.json            counts, host comparison, column-order checks, warnings
  stage1_build_record.json  Python and package versions, builder commit, options

Stage 2 adds the root Dataset from the crate text, the authors, and fills the placeholders below.
Inputs: the crate's tree, its checksum manifest (tree_checksums.py), the host listing (PhysioNet
SHA256SUMS.txt, or the Synapse DOI snapshot cached by `snapshot`), the data dictionaries in the tree,
and the b2aiprep field map at the release tag. Release-specific facts (versions, dates, URLs,
participant-folder layout, file descriptions, software, provenance) live in the release folder
(--release releases/<version>); local locations are options. Files matching `restricted` are
hashed elsewhere and never opened here.

`build --store` also copies the public outputs (not the snapshot, not local paths) to
<release>/stage1/<crate>/, which stage 2 and umbrella.py read by default, so the crates can be rebuilt
from the repository alone.

    python -I stage1.py snapshot <crate> --release DIR --out DIR      # read-only Synapse query (needs SAGE_PAT)
    python -I stage1.py build <crate> --release DIR --tree DIR --manifest TSV --out DIR
        [--sha256sums FILE] [--b2aiprep-repo DIR] [--validate [--fairscape-models DIR]] [--store]
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    add_release_arg,
    build_record,
    import_fairscape_models,
    load_config,
    slug,
    write_build_record,
)

ROOT_PLACEHOLDER = "ROOT_CRATE_ID"  # stage 2: root Dataset @id
DEPOSIT_PLACEHOLDER = "CRATE_DEPOSIT_URL"  # stage 2: where manifest.tsv etc. are published
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
HF_REVISION = re.compile(r"[0-9a-f]{40}")  # a Hugging Face git commit
# what `build --store` copies to <release>/stage1/<crate>/ (manifest.tsv gzipped); stage 2 and umbrella.py read it
STORED_FILES = ("entities.json", "report.json", "recordings_by_task.tsv", "manifest.tsv")

FORMATS = {
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".parquet": "application/vnd.apache.parquet",
    ".md": "text/markdown",
    ".html": "text/html",
    ".flac": "audio/flac",
    ".txt": "text/plain",
    "": "text/plain",
}
XSD_TYPES = {
    "xsd:string": "string",
    "xsd:integer": "integer",
    "xsd:int": "integer",
    "xsd:decimal": "number",
    "xsd:float": "number",
    "xsd:double": "number",
    "xsd:boolean": "boolean",
    "xsd:date": "string",
    "xsd:dateTime": "string",
    "xsd:time": "string",
}
JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def human_size(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def file_format(path):
    return FORMATS.get(Path(path).suffix.lower(), "application/octet-stream")


def read_tsv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ---------------------------------------------------------------- host listings
def snapshot_path(cfg, crate):
    return Path(cfg["out_dir"]) / crate / "synapse_snapshot.tsv"


def cmd_snapshot(cfg, crate):
    """Cache the DOI snapshot rows (path, id, version, md5, size). Read only: one table query plus
    one GET per parent folder to turn parentId into a path below <synapse_folder>/<synapse_subfolder>.
    """
    import logging
    from concurrent.futures import ThreadPoolExecutor

    import synapseclient

    c = cfg["crates"][crate]
    logging.disable(logging.WARNING)
    syn = synapseclient.Synapse(silent=True)
    syn.login(authToken=os.environ["SAGE_PAT"], silent=True)
    q = syn.tableQuery(
        f"SELECT id, name, parentId, currentVersion, dataFileMD5Hex, dataFileSizeBytes "
        f"FROM {c['snapshot']}"
    ).asDataFrame()

    folders = {}  # id -> (name, parentId)
    todo = set(q["parentId"])
    with ThreadPoolExecutor(16) as ex:
        while todo:
            for fid, ent in zip(todo, ex.map(lambda i: syn.restGET(f"/entity/{i}"), todo)):
                folders[fid] = (ent["name"], ent["parentId"])
            todo = {p for _, p in folders.values() if p not in folders and p != c["synapse_folder"]}
            if len(folders) > 10 * len(q):
                sys.exit("folder walk did not reach the dataset folder")

    def folder_path(fid):
        parts = []
        while fid != c["synapse_folder"]:
            name, fid = folders[fid]
            parts.append(name)
        if not parts or parts[-1] != c["synapse_subfolder"]:
            raise ValueError(f"not under {c['synapse_subfolder']}/")
        return "/".join(reversed(parts[:-1]))

    id_path = {}
    for r in q.itertuples():
        base = folder_path(r.parentId)
        id_path[r.id] = f"{base}/{r.name}" if base else r.name
    out = snapshot_path(cfg, crate)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("path\tsynapse_id\tversion\tmd5\tsize_bytes\n")
        for r in sorted(q.itertuples(), key=lambda r: id_path[r.id]):
            fh.write(
                f"{id_path[r.id]}\t{r.id}\t{int(r.currentVersion)}\t{r.dataFileMD5Hex}\t{int(r.dataFileSizeBytes)}\n"
            )
    print(f"{c['snapshot']}: {len(q)} rows -> {out}")


def host_rows(cfg, crate, local, warnings):
    """Released files as the host serves them, checked against the local manifest. Exits on any mismatch."""
    c = cfg["crates"][crate]
    rows, problems = [], []
    if c["host"] == "physionet":
        remote = {}
        if not cfg.get("sha256sums"):
            sys.exit(
                f"{crate} is hosted on PhysioNet: pass --sha256sums (the version's SHA256SUMS.txt)"
            )
        with open(cfg["sha256sums"], encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"^([0-9a-f]{64}) [ *]?(.+)$", line.rstrip("\n"))
                if m:
                    remote[m.group(2)] = m.group(1)
                elif line.strip():
                    problems.append(f"unparsed SHA256SUMS line {line[:40]!r}")
        for p, sha in sorted(remote.items()):
            url = c["base_url"] + p
            if p in local:
                if local[p]["sha256"] != sha:
                    problems.append(f"sha256 differs: {p}")
                rows.append({**local[p], "url": url, "synapse_id": ""})
            elif sha == EMPTY_SHA256:
                warnings.append(
                    f"{p}: on PhysioNet only, empty file; listed with size 0, no entity"
                )
                rows.append(
                    {
                        "path": p,
                        "size_bytes": 0,
                        "sha256": sha,
                        "md5": hashlib.md5(b"").hexdigest(),
                        "url": url,
                        "synapse_id": "",
                        "host_only": True,
                    }
                )
            else:
                problems.append(f"on PhysioNet only and not empty: {p}")
        problems += [f"local only: {p}" for p in sorted(set(local) - set(remote))]
    else:
        snap_file = snapshot_path(cfg, crate)
        if not snap_file.exists():
            sys.exit(f"run `stage1.py snapshot {crate}` with the same --out first")
        snap = {r["path"]: r for r in read_tsv(snap_file)}
        for p, r in sorted(snap.items()):
            if p not in local:
                problems.append(f"snapshot only: {p}")
                continue
            if (local[p]["md5"], local[p]["size_bytes"]) != (r["md5"], int(r["size_bytes"])):
                problems.append(f"md5/size differs: {p}")
            sid = f"{r['synapse_id']}.{r['version']}"
            rows.append(
                {**local[p], "url": f"https://www.synapse.org/Synapse:{sid}", "synapse_id": sid}
            )
        problems += [f"local only: {p}" for p in sorted(set(local) - set(snap))]
    if problems:
        print("\n".join(problems[:30]), file=sys.stderr)
        sys.exit(
            f"{len(problems)} differences between the local tree and {c['host']}; fix before building"
        )
    return rows


# ---------------------------------------------------------------- data dictionaries -> schemas
def dictionary_columns(path):
    """(table description, [(column, property dict)]) from either dictionary format in the release."""
    with open(path) as fh:
        d = json.load(fh)
    cols = []
    if isinstance(d.get("fields"), list):  # features / triage tables
        desc = d.get("description", "")
        for f in d["fields"]:
            prop = {
                "description": f.get("description") or "",
                "type": f.get("type") if f.get("type") in JSON_TYPES else "string",
            }
            if f.get("type") not in JSON_TYPES:
                prop["source-type"] = f.get("type")
            if f.get("extras"):
                prop["extras"] = f["extras"]
            cols.append((f["name"], prop))
        return desc, cols
    if (
        len(d) == 1
        and isinstance(next(iter(d.values())), dict)
        and "data_elements" in next(iter(d.values()))
    ):
        table = next(iter(d.values()))  # phenotype tables
        for name, el in table["data_elements"].items():
            vt = el.get("valueType") or el.get("datatype") or ["xsd:string"]
            vt = vt[0] if isinstance(vt, list) else vt
            prop = {"description": el.get("description") or "", "type": XSD_TYPES.get(vt, "string")}
            if vt not in XSD_TYPES:
                prop["source-type"] = vt
            if el.get("termURL"):
                prop["valueURL"] = el["termURL"]
            if el.get("choices"):
                prop["choices"] = [
                    {"value": ch.get("value"), "label": (ch.get("name") or {}).get("en")}
                    for ch in el["choices"]
                ]
            if el.get("unit"):
                prop["unit"] = el["unit"]
            cols.append((name, prop))
        return table.get("description", ""), cols
    if d and all(
        isinstance(v, dict) and "description" in v for v in d.values()
    ):  # BIDS-style sidecar
        for name, el in d.items():
            prop = {"description": el.get("description") or "", "type": None}
            if el.get("units"):
                prop["unit"] = el["units"]
            if isinstance(el.get("levels"), dict):
                prop["choices"] = [{"value": k, "label": v} for k, v in el["levels"].items()]
            cols.append((name, prop))
        return "", cols
    return None


# a leading zero (pseudonymous IDs such as 002475, session labels such as 01) means a string
INT_RE, NUM_RE = re.compile(r"^-?(0|[1-9]\d*)$"), re.compile(
    r"^-?((0|[1-9]\d*)(\.\d*)?|\.\d+)([eE][-+]?\d+)?$|^-?(inf|nan)$", re.I
)
ARROW_TYPES = {
    "int": "integer",
    "uint": "integer",
    "float": "number",
    "double": "number",
    "bool": "boolean",
    "string": "string",
    "large_string": "string",
    "list": "array",
    "large_list": "array",
    "struct": "object",
}


def data_types(path, restricted):
    """Column -> JSON type read from the data file: parquet schema, or the TSV values (types only, nothing kept)."""
    if restricted:
        return {}
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return {
            f.name: next((v for k, v in ARROW_TYPES.items() if str(f.type).startswith(k)), "string")
            for f in pq.read_schema(path)
        }
    if path.suffix == ".tsv":
        with open(path, newline="") as fh:
            reader = csv.reader(fh, delimiter="\t")
            header = next(reader)
            kind = ["integer"] * len(header)
            seen = [False] * len(header)
            for row in reader:
                for i, v in enumerate(row[: len(header)]):
                    if v == "" or v.lower() == "n/a":
                        continue
                    seen[i] = True
                    if kind[i] == "integer" and not INT_RE.match(v):
                        kind[i] = "number" if NUM_RE.match(v) else "string"
                    elif kind[i] == "number" and not NUM_RE.match(v):
                        kind[i] = "string"
        return {h: (k if s else "string") for h, k, s in zip(header, kind, seen)}
    return {}


def data_columns(path, restricted):
    """Column names in file order, or None when the file is restricted or not tabular."""
    if restricted:
        return None
    if path.suffix == ".tsv":
        with open(path, newline="") as fh:
            return next(csv.reader(fh, delimiter="\t"))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_schema(path).names
    return None


def table_shape(path, restricted):
    """(rowCount, columnCount) without reading values into memory; None for restricted files."""
    if restricted:
        return None
    if path.suffix == ".tsv":
        with open(path, newline="") as fh:
            reader = csv.reader(fh, delimiter="\t")
            header = next(reader)
            return sum(1 for _ in reader), len(header)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        md = pq.read_metadata(path)
        return md.num_rows, md.num_columns
    return None


# ---------------------------------------------------------------- entities
class Builder:
    def __init__(self, cfg, crate):
        self.cfg, self.crate = cfg, crate
        self.c = cfg["crates"][crate]
        self.tree = Path(cfg["tree"])
        self.restricted = [re.compile(p) for p in cfg["restricted"]]
        self.sub_kinds = [{**k, "rx": re.compile(k["pattern"])} for k in cfg["participant_files"]]
        self.entities, self.warnings, self.checks = [], [], []

    def eid(self, kind, name):
        return f"{self.c['id_prefix']}-{kind}-{slug(name)}"

    def pick(self, value):
        """Per-crate value: a dict keyed by '<cohort>_<tier>', cohort or tier (most specific wins), else the value."""
        if not isinstance(value, dict) or "@id" in value:
            return value
        for k in (f"{self.c['cohort']}_{self.c['tier']}", self.c["cohort"], self.c["tier"]):
            if k in value:
                return value[k]
        return None

    def applies(self, item):
        return self.c["cohort"] in item.get("cohorts", [self.c["cohort"]]) and self.c[
            "tier"
        ] in item.get("tiers", [self.c["tier"]])

    def is_restricted(self, rel):
        return any(p.search(rel) for p in self.restricted)

    def base(self, guid, types, name, description):
        return {
            "@id": guid,
            "@type": types,
            "name": name,
            "description": description,
            "author": self.cfg["author"],
            "version": self.c["version"],
            "isPartOf": [{"@id": ROOT_PLACEHOLDER}],
        }

    def dataset(self, rel, row, description, kind="dataset", **extra):
        e = self.base(
            self.eid(kind, rel), ["prov:Entity", "https://w3id.org/EVI#Dataset"], rel, description
        )
        e.update(
            {
                "additionalType": "Dataset",
                "datePublished": self.c["date_published"],
                "keywords": self.keywords(),
                "format": file_format(rel),
                "contentUrl": row["url"],
                "sha256": row["sha256"],
                "md5": row["md5"],
                "contentSize": human_size(int(row["size_bytes"])),
            }
        )
        if row.get("synapse_id"):
            e["identifier"] = row["synapse_id"]
        e.update(extra)
        self.entities.append(e)
        return e

    def keywords(self):
        return [
            "Bridge2AI-Voice",
            self.c["cohort"],
            f"{self.c['tier']} access",
            f"release {self.c['version']}",
        ]

    def schema(self, rel, desc, cols, file_cols):
        """TabularSchema from the dictionary; index follows the data file's header when it can be read."""
        names = [n for n, _ in cols]
        if file_cols is None:
            order = names
            self.checks.append(
                {
                    "table": rel,
                    "column_order": (
                        "not checked (restricted file)"
                        if self.is_restricted(rel)
                        else "not checked"
                    ),
                }
            )
        else:
            missing, extra = sorted(set(names) - set(file_cols)), sorted(
                set(file_cols) - set(names)
            )
            self.checks.append(
                {
                    "table": rel,
                    "columns_in_file": len(file_cols),
                    "columns_in_dictionary": len(names),
                    "in_dictionary_not_file": missing,
                    "in_file_not_dictionary": extra,
                    "same_order": [n for n in names if n in file_cols]
                    == [n for n in file_cols if n in names],
                }
            )
            if missing or extra:
                self.warnings.append(
                    f"{rel}: dictionary and file columns differ ({len(missing)} missing, {len(extra)} extra)"
                )
            order = file_cols
        props = dict(cols)
        properties = {}
        for i, name in enumerate(order):
            p = dict(props.get(name, {"description": "", "type": "string"}))
            if not p["description"]:
                self.warnings.append(f"{rel}: column {name} has no description")
            properties[name] = {**p, "index": i}
        guid = self.eid("schema", rel)
        e = {
            "@id": guid,
            "@type": "EVI:Schema",
            "EVI:schemaType": "tabular",
            "name": f"Schema for {rel}",
            "description": desc or f"Columns of {rel}, from its data dictionary.",
            "properties": properties,
            "type": "object",
            "additionalProperties": False,
            "required": [],
            "separator": "\t" if rel.endswith(".tsv") else None,
            "header": True,
            "isPartOf": [{"@id": ROOT_PLACEHOLDER}],
        }
        self.entities.append(e)
        return guid

    def build(self, local):
        rows = host_rows(self.cfg, self.crate, local, self.warnings)
        by_path = {r["path"]: r for r in rows}
        sub_rows = [r for r in rows if r["path"].startswith("sub-")]
        top_rows = [r for r in rows if not r["path"].startswith("sub-")]
        paired = set()

        # tables with a data dictionary next to them: X.tsv|X.parquet + X.json
        for r in top_rows:
            p = Path(r["path"])
            if p.suffix not in (".tsv", ".parquet"):
                continue
            dict_rel = str(p.with_suffix(".json"))
            if dict_rel not in by_path:
                self.warnings.append(f"{r['path']}: no data dictionary")
                continue
            parsed = dictionary_columns(self.tree / dict_rel)
            if parsed is None:
                self.warnings.append(f"{dict_rel}: not a recognized data dictionary")
                continue
            desc, cols = parsed
            restricted = self.is_restricted(r["path"])
            if any(
                p["type"] is None for _, p in cols
            ):  # sidecar without types: read them from the data file
                types = data_types(self.tree / r["path"], restricted)
                for name, p in cols:
                    if p["type"] is None:
                        p["type"] = types.get(name, "string")
                        p["typeSource"] = "inferred from the data file"
            file_cols = data_columns(self.tree / r["path"], restricted)
            schema_id = self.schema(r["path"], desc, cols, file_cols)
            shape = table_shape(self.tree / r["path"], restricted)
            dict_entity = self.dataset(
                dict_rel,
                by_path[dict_rel],
                f"Data dictionary for {r['path']}: one entry per column.",
            )
            extra = {
                "evi:Schema": {"@id": schema_id},
                "additionalDocumentation": dict_entity["contentUrl"],
            }
            if shape:
                extra.update(rowCount=shape[0], columnCount=shape[1])
            else:
                extra["columnCount"] = len(cols)
            self.dataset(r["path"], r, desc or f"Table {r['path']}.", **extra)
            paired.update({r["path"], dict_rel})

        # other top-level files
        for r in top_rows:
            if r["path"] in paired or r.get("host_only"):
                continue
            self.dataset(
                r["path"],
                r,
                self.cfg["top_level_descriptions"].get(
                    Path(r["path"]).name, f"Release file {r['path']}."
                ),
            )

        # participant folders: three collection entities, files listed in manifest.tsv
        if sub_rows:
            self.collections(sub_rows)
        elif self.c["tier"] == "controlled":
            sys.exit("controlled tree without participant folders")
        self.software()
        self.models()
        self.provenance()
        return rows

    def collections(self, sub_rows):
        groups = defaultdict(list)
        for r in sub_rows:
            kind = next((k["kind"] for k in self.sub_kinds if k["rx"].match(r["path"])), None)
            if kind is None:
                sys.exit(f"unexpected file in participant folders: {r['path']}")
            groups[kind].append(r)
        for k in self.sub_kinds:
            kind, desc = k["kind"], k["description"]
            rs = groups.get(kind, [])
            if not rs:
                self.warnings.append(f"no {kind} in participant folders")
                continue
            participants = {r["path"].split("/")[0] for r in rs}
            total = sum(int(r["size_bytes"]) for r in rs)
            e = self.base(
                self.eid("collection", kind),
                ["prov:Entity", "https://w3id.org/EVI#Dataset"],
                kind.replace("-", " ").capitalize(),
                desc,
            )
            e.update(
                {
                    "additionalType": "Dataset",
                    "datePublished": self.c["date_published"],
                    "keywords": self.keywords(),
                    "format": file_format(rs[0]["path"]),
                    "contentUrl": (
                        f"https://www.synapse.org/Synapse:{self.c['snapshot']}"
                        if self.c["host"] == "synapse"
                        else self.c["base_url"]
                    ),
                    "contentSize": human_size(total),
                    "sampleSize": len(rs),
                    "evi:fileCount": len(rs),
                    "evi:participantCount": len(participants),
                    "additionalDocumentation": f"{DEPOSIT_PLACEHOLDER}/manifest.tsv",
                }
            )
            if k.get("schema"):
                e["evi:Schema"] = {"@id": self.collection_schema(kind, k["schema"], rs, groups)}
            if k.get("task_pattern"):
                e["hasSummaryStatistics"] = {"@id": self.eid("dataset", "recordings_by_task.tsv")}
                self.task_counts = (re.compile(k["task_pattern"]), rs)
            self.entities.append(e)

    def collection_schema(self, kind, spec, rs, groups):
        """Schema for a participant-folder collection: tabular (TSVs), json (sidecars) or signal (audio)."""
        from concurrent.futures import ThreadPoolExecutor

        guid = self.eid("schema", kind)
        base = {
            "@id": guid,
            "@type": "EVI:Schema",
            "name": f"Schema for {kind.replace('-', ' ')}",
            "isPartOf": [{"@id": ROOT_PLACEHOLDER}],
        }
        if spec["type"] == "signal":
            sidecars = groups.get("recording-sidecars", [])
            if not sidecars:
                sys.exit(f"{kind}: no recording sidecars to read the audio format from")
            with ThreadPoolExecutor(16) as ex:
                meta = list(
                    ex.map(lambda r: json.loads((self.tree / r["path"]).read_text()), sidecars)
                )
            rates = Counter(m.get("audio_sample_rate") for m in meta)
            channels = Counter(m.get("audio_channel_count") for m in meta)
            if len(rates) != 1 or len(channels) != 1 or len(meta) != len(rs):
                self.warnings.append(
                    f"{kind}: sidecars give sample rates {dict(rates)}, channel counts {dict(channels)}"
                )
            props = {
                f"channel-{i + 1}": {
                    "description": (
                        "Voice signal" if next(iter(channels)) == 1 else f"Channel {i + 1}"
                    ),
                    "index": i,
                    "type": "number",
                    "adcResolution": spec["bit_depth"],
                }
                for i in range(int(next(iter(channels))) if len(channels) == 1 else 1)
            }
            base.update(
                {
                    "EVI:schemaType": "signal",
                    "properties": props,
                    "format": file_format(rs[0]["path"]),
                    "description": f"Audio format of every recording: {spec['bit_depth']}-bit PCM in FLAC, as stated in each recording's sidecar.",
                }
            )
            if len(rates) == 1:
                base.update(
                    {"samplingFrequency": float(next(iter(rates))), "samplingFrequencyUnit": "Hz"}
                )
            self.entities.append(base)
            return guid
        desc = field_map_descriptions(self.cfg, spec["field_map_table"])
        types, order = {}, []
        if spec["type"] == "tabular":
            for r in rs:
                with open(self.tree / r["path"], newline="") as fh:
                    reader = csv.reader(fh, delimiter="\t")
                    header = next(reader)
                    order += [h for h in header if h not in types]
                    for h in header:
                        types.setdefault(h, None)
                    for row in reader:
                        for h, v in zip(header, row):
                            if v == "" or v.lower() == "n/a":
                                continue
                            t = (
                                "integer"
                                if INT_RE.match(v)
                                else "number" if NUM_RE.match(v) else "string"
                            )
                            types[h] = merge_type(types[h], t)
        else:
            with ThreadPoolExecutor(16) as ex:
                docs = ex.map(lambda r: json.loads((self.tree / r["path"]).read_text()), rs)
                for d in docs:
                    for k, v in d.items():
                        if k not in types:
                            types[k] = None
                            order.append(k)
                        if v is not None:
                            types[k] = merge_type(types[k], json_type(v))
        missing = [c for c in order if not desc.get(c)]
        if missing:
            self.warnings.append(f"{kind}: no field-map description for {missing}")
        base.update(
            {
                "EVI:schemaType": "tabular" if spec["type"] == "tabular" else "json",
                "description": f"Columns of the {kind.replace('-', ' ')}, described by the b2aiprep field map ({spec['field_map_table']}).",
                "properties": {
                    c: {"description": desc.get(c, ""), "index": i, "type": types[c] or "string"}
                    for i, c in enumerate(order)
                },
                "type": "object",
                "additionalProperties": False,
                "required": [],
            }
        )
        if spec["type"] == "tabular":
            base.update({"separator": "\t", "header": True})
        self.entities.append(base)
        return guid

    def models(self):
        """MLModel entities; sha256 of the weight file comes from software.json (fetch_model_hashes.py)."""
        self.model_ids = {}
        for m in self.cfg.get("models", []):
            if not self.applies(m):
                continue
            e = self.base(
                self.eid("model", m["key"]),
                ["prov:Entity", "https://w3id.org/EVI#MLModel"],
                m["name"],
                m["description"],
            )
            e.update(
                {
                    "author": m["author"],
                    "version": m["revision"],
                    "additionalType": "MLModel",
                    "format": m["format"],
                    "modelTask": m["task"],
                }
            )
            for k in (
                ("identifier",) if m.get("repo") else ("sha256", "identifier")
            ):  # Hugging Face: sha256 after the URLs
                if m.get(k):
                    e[k] = m[k]
            if not m.get("repo"):  # not on Hugging Face: TF-Hub, torchaudio asset, Ollama
                e["url"] = e["contentUrl"] = m["url"]
                self.model_ids[m["key"]] = e["@id"]
                self.entities.append(e)
                continue
            if not HF_REVISION.fullmatch(str(m["revision"])):
                # no commit to pin (e.g. "not recorded"): link the repository, not a revision path
                e["url"] = e["contentUrl"] = m.get("url") or f"https://huggingface.co/{m['repo']}"
                self.warnings.append(
                    f"model {m['name']}: revision {m['revision']!r} is not a commit; linked to the repository"
                )
                self.model_ids[m["key"]] = e["@id"]
                self.entities.append(e)
                continue
            e["url"] = f"https://huggingface.co/{m['repo']}/tree/{m['revision']}"
            e["contentUrl"] = (
                f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['file']}"
                if m["file"]
                else e["url"]
            )
            if m.get("sha256"):
                e["sha256"] = m["sha256"]
            elif m["file"]:
                self.warnings.append(
                    f"model {m['name']}: no sha256 for {m['file']} in software.json (fetch_model_hashes.py)"
                )
            self.model_ids[m["key"]] = e["@id"]
            self.entities.append(e)

    def software(self):
        self.software_ids = {}
        for s in self.cfg["software"]:
            if not self.applies(s):
                continue
            # author: from software.json only (fetch_pypi_hashes.py fills it from PyPI), so the
            # crate does not depend on what happens to be installed where the builder runs
            author = (s.get("author") or "").strip() or None
            # check_installed: if this package is installed here at another version, warn (the release
            # environment and software.json disagree); not installed is normal and not checked
            if s.get("check_installed"):
                try:
                    installed = metadata.version(s["dist"])
                except metadata.PackageNotFoundError:
                    installed = None
                if installed is not None and installed != s["version"]:
                    self.warnings.append(
                        f"software {s['name']}: config {s['version']}, installed {installed}"
                    )
            if not author:
                self.warnings.append(
                    f"software {s['name']}: no author in software.json (fetch_pypi_hashes.py)"
                )
            e = self.base(
                self.eid("software", f"{s['name']}-{s['version']}"),
                ["prov:Entity", "https://w3id.org/EVI#Software"],
                s["name"],
                s["description"],
            )
            e.update(
                {
                    "author": author or "unknown",
                    "version": s["version"],
                    "additionalType": "Software",
                    "format": "Python package",
                    "contentUrl": s.get("content_url", s["url"]),
                    "url": s["url"],
                }
            )
            for k in ("identifier", "md5", "sha256"):
                if s.get(k):
                    e[k] = s[k]
            if s.get("code_repository"):
                e["codeRepository"] = s["code_repository"]
            if s.get(
                "related_identifiers"
            ):  # DataCite relation types, e.g. IsVersionOf a Zenodo concept DOI
                e["relatedIdentifier"] = s["related_identifiers"]
            self.software_ids[s["key"]] = e["@id"]
            self.entities.append(e)

    def provenance(self):
        """Unreleased inputs/intermediates, agents, and one Computation per RELEASE.md step (provenance.json)."""
        prov = self.cfg["provenance"]
        rel = prov["release"]
        fill = {k: v for k, v in rel.items() if isinstance(v, str)}

        def text(v):
            return self.pick(v).format_map(fill) if self.pick(v) else self.pick(v)

        released = [e for e in self.entities if "EVI#Dataset" in str(e["@type"])]
        unreleased, agents_used = {}, {}
        for u in prov["unreleased"]:
            if not self.applies(u):
                continue
            e = self.base(
                self.eid("unreleased", u["key"]),
                ["prov:Entity", "https://w3id.org/EVI#Dataset"],
                u["name"],
                self.pick(u["description"]),
            )
            e.update(
                {
                    "additionalType": "Dataset",
                    "datePublished": u["date"],
                    "keywords": self.keywords(),
                    "format": u["format"],
                    "evi:released": False,
                }
            )
            if self.pick(u.get("sha256")):
                e["sha256"] = self.pick(u["sha256"])
            unreleased[u["key"]] = e
            self.entities.append(e)
        for c in prov["computations"]:
            if not self.applies(c):
                continue
            cid = self.eid("computation", c["key"])
            missing_sw = [k for k in c.get("software", []) if k not in self.software_ids]
            if missing_sw:
                sys.exit(
                    f"computation {c['key']}: software {missing_sw} not in software.json for this crate"
                )
            generated = [
                unreleased[k]["@id"]
                for k in (self.pick(c.get("produces")) or [])
                if k in unreleased
            ]
            patterns = [re.compile(p) for p in (self.pick(c.get("generates")) or [])]
            for e in released:
                if any(p.search(e["name"]) for p in patterns):
                    generated.append(e["@id"])
            for gid in generated:
                target = next(x for x in self.entities if x["@id"] == gid)
                target.setdefault("generatedBy", []).append({"@id": cid})
            if patterns and not any(g for g in generated if "-unreleased-" not in g):
                self.warnings.append(f"computation {c['key']}: its patterns match no released file")
            agent = prov["agents"][rel["run_by"][c.get("run_by", "release")]]
            agents_used[agent["@id"]] = agent
            comp = {
                "@id": cid,
                "@type": ["prov:Activity", "https://w3id.org/EVI#Computation"],
                "additionalType": "Computation",
                "name": c["name"],
                "description": text(c["description"]),
                "runBy": {"@id": agent["@id"]},
                "dateCreated": rel["dates"][c["date"]],
                "usedSoftware": [{"@id": self.software_ids[k]} for k in c.get("software", [])],
                "usedMLModel": [
                    {"@id": self.model_ids[k]} for k in c.get("models", []) if k in self.model_ids
                ],
                "usedDataset": [
                    {"@id": unreleased[k]["@id"]}
                    for k in (self.pick(c.get("uses")) or [])
                    if k in unreleased
                ],
                "generated": [{"@id": g} for g in generated],
                "isPartOf": [{"@id": ROOT_PLACEHOLDER}],
            }
            if self.pick(c.get("command")):
                comp["command"] = text(c["command"])
            self.entities.append(comp)
        orgs = {
            a["affiliation"]["@id"]
            for a in agents_used.values()
            if isinstance(a.get("affiliation"), dict)
        }
        for a in list(agents_used.values()) + [
            o for o in prov["agents"].values() if o["@id"] in orgs
        ]:
            self.entities.append(dict(a))


def field_map_descriptions(cfg, table):
    """column -> description for one field-map table, read from the b2aiprep tag (git show).

    The repository is --b2aiprep-repo, by default the b2aiprep clone this script sits in; it needs the tag.
    """
    import subprocess

    fm = cfg["field_map"]
    r = subprocess.run(
        ["git", "-C", str(cfg["b2aiprep_repo"]), "show", f"{fm['ref']}:{fm['path']}"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        sys.exit(
            f"cannot read the field map at b2aiprep {fm['ref']} from {cfg['b2aiprep_repo']} "
            f"(git fetch --tags?): {r.stderr.strip()[:200]}"
        )
    text = r.stdout
    rows = list(csv.DictReader(text.splitlines()))
    out = {
        r["column_name"]: r["description"]
        for r in rows
        if r["schema_name"] == table and r["description"]
    }
    for (
        r
    ) in (
        rows
    ):  # a column the table does not describe: the same column's description in another table
        if r["description"]:
            out.setdefault(r["column_name"], r["description"])
    return out


JSON_VALUE_TYPES = [
    (bool, "boolean"),
    (int, "integer"),
    (float, "number"),
    (str, "string"),
    (list, "array"),
    (dict, "object"),
]


def json_type(v):
    return next(t for cls, t in JSON_VALUE_TYPES if isinstance(v, cls))


def merge_type(a, b):
    if a is None or a == b:
        return b
    return "number" if {a, b} == {"integer", "number"} else "string"


def write_outputs(b, rows):
    out = Path(b.cfg["out_dir"]) / b.crate
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.tsv", "w") as fh:
        fh.write("path\tsize_bytes\tsha256\tmd5\turl\tsynapse_id\n")
        for r in sorted(rows, key=lambda r: r["path"]):
            fh.write(
                f"{r['path']}\t{r['size_bytes']}\t{r['sha256']}\t{r['md5']}\t{r['url']}\t{r['synapse_id']}\n"
            )
    extra_files = {
        "manifest.tsv": "Every released file with its size, SHA-256 and MD5 checksums and download URL."
    }
    if getattr(b, "task_counts", None):
        rec, ppl = Counter(), defaultdict(set)
        task_re, recordings = b.task_counts
        for r in recordings:
            m = task_re.search(r["path"])
            if not m:
                sys.exit(f"recording without a task label: {r['path']}")
            rec[m.group(1)] += 1
            ppl[m.group(1)].add(r["path"].split("/")[0])
        with open(out / "recordings_by_task.tsv", "w") as fh:
            fh.write("task\trecordings\tparticipants\n")
            for t in sorted(rec):
                fh.write(f"{t}\t{rec[t]}\t{len(ppl[t])}\n")
        extra_files["recordings_by_task.tsv"] = (
            "Number of recordings and participants for each recording task."
        )
    for name, desc in extra_files.items():
        data = (out / name).read_bytes()
        row = {
            "url": f"{DEPOSIT_PLACEHOLDER}/{name}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "md5": hashlib.md5(data).hexdigest(),
            "size_bytes": len(data),
        }
        b.dataset(name, row, desc)
    with open(out / "entities.json", "w") as fh:
        json.dump(b.entities, fh, indent=1, ensure_ascii=False)
    types = Counter(
        e["@type"] if isinstance(e["@type"], str) else e["@type"][-1].split("#")[-1]
        for e in b.entities
    )
    with_checksum = sum(1 for e in b.entities if e.get("sha256") or e.get("md5"))
    released = [
        e
        for e in b.entities
        if "EVI#Dataset" in str(e["@type"])
        and e.get("evi:released", True)
        and not str(e.get("contentUrl", "")).startswith(DEPOSIT_PLACEHOLDER)
    ]
    no_step = [e["name"] for e in released if not e.get("generatedBy")]
    if no_step:
        b.warnings.append(
            f"{len(no_step)} released entities have no generating step: {no_step[:5]}"
        )
    # the grader's checksum coverage counts Dataset and Software entities (evi:totalEntities)
    dataset_like = sum(
        1
        for e in b.entities
        if "EVI#Dataset" in str(e["@type"]) or "EVI#Software" in str(e["@type"])
    )
    models = [e for e in b.entities if "EVI#MLModel" in str(e["@type"])]
    report = {
        "crate": b.crate,
        "released_files": len(rows),
        "released_bytes": sum(int(r["size_bytes"]) for r in rows),
        "entities": dict(types),
        "dataset_and_software_with_checksum": f"{with_checksum - sum(1 for m in models if m.get('sha256'))}/{dataset_like}",
        "models_with_checksum": f"{sum(1 for m in models if m.get('sha256'))}/{len(models)}",
        "warnings": b.warnings,
        "column_checks": b.checks,
    }
    with open(out / "report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    return out, report


def stored_dir(release_dir, crate):
    """Where `build --store` keeps a crate's public stage-1 outputs in the release folder."""
    return Path(release_dir) / "stage1" / crate


def store_outputs(cfg, crate, out, args):
    """Copy the public stage-1 outputs into the release folder: entities.json, report.json,
    recordings_by_task.tsv and manifest.tsv (as manifest.tsv.gz, byte-stable), plus a build record
    without local paths. The Synapse snapshot and the full build record stay in the work folder.
    """
    import gzip
    import shutil

    dest = stored_dir(cfg["release_dir"], crate)
    dest.mkdir(parents=True, exist_ok=True)
    for name in STORED_FILES:
        target = dest / (name + ".gz" if name == "manifest.tsv" else name)
        if not (out / name).exists():
            target.unlink(missing_ok=True)
            continue
        if name == "manifest.tsv":
            with open(out / name, "rb") as src, open(target, "wb") as raw:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                    shutil.copyfileobj(src, gz)
        else:
            shutil.copyfile(out / name, target)
    keep = {"cmd", "crate", "validate", "store"}  # every other option is a local path
    record = build_record("stage1 build", {k: v for k, v in vars(args).items() if k in keep})
    record["packages"].pop("fairscape-models (imported from)", None)  # a local path
    (dest / "stage1_build_record.json").write_text(json.dumps(record, indent=1) + "\n")
    return dest


def read_manifest(folder):
    """manifest.tsv bytes from a stage-1 folder: the work folder's manifest.tsv or a stored manifest.tsv.gz."""
    import gzip

    folder = Path(folder)
    if (folder / "manifest.tsv").exists():
        return (folder / "manifest.tsv").read_bytes()
    if (folder / "manifest.tsv.gz").exists():
        return gzip.decompress((folder / "manifest.tsv.gz").read_bytes())
    return None


def validate(entities, models_dir=None):
    """Validate each entity against fairscape-models (Dataset, Software, TabularSchema)."""
    import_fairscape_models(models_dir)
    from fairscape_models.computation import Computation
    from fairscape_models.dataset import Dataset
    from fairscape_models.mlmodel import MLModel
    from fairscape_models.person import Organization, Person
    from fairscape_models.schema.base import Schema
    from fairscape_models.schema.signal import SignalSchema
    from fairscape_models.schema.tabular import TabularSchema
    from fairscape_models.software import Software

    errors = []
    for e in entities:
        t = str(e["@type"])
        st = e.get("EVI:schemaType")
        model = (
            Software
            if "Software" in t
            else (
                MLModel
                if "MLModel" in t
                else (
                    SignalSchema
                    if st == "signal"
                    else (
                        Schema
                        if st == "json"
                        else (
                            TabularSchema
                            if "Schema" in t
                            else (
                                Computation
                                if "Computation" in t
                                else (
                                    Person
                                    if t == "Person"
                                    else Organization if t == "Organization" else Dataset
                                )
                            )
                        )
                    )
                )
            )
        )
        probe = {
            k: v for k, v in e.items() if not (k == "isPartOf" and v == [{"@id": ROOT_PLACEHOLDER}])
        }
        probe = {
            k: v
            for k, v in probe.items()
            if not (isinstance(v, str) and v.startswith(DEPOSIT_PLACEHOLDER))
        }
        try:
            model.model_validate(probe)
        except Exception as ex:  # pydantic ValidationError
            errors.append(f"{e['@id']}: {str(ex).splitlines()[0]} | {str(ex).splitlines()[1:3]}")
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("snapshot", "build"):
        p = sub.add_parser(name)
        p.add_argument("crate")
        add_release_arg(p)
        p.add_argument(
            "--out",
            required=True,
            type=Path,
            metavar="DIR",
            help="work folder; outputs go to DIR/<crate>/",
        )
        if name == "build":
            p.add_argument(
                "--tree", required=True, type=Path, help="the crate's released tree (read only)"
            )
            p.add_argument(
                "--manifest",
                required=True,
                type=Path,
                help="tree_checksums.py output (.tsv) for --tree",
            )
            p.add_argument(
                "--sha256sums",
                type=Path,
                help="PhysioNet crates: the published version's SHA256SUMS.txt",
            )
            p.add_argument(
                "--b2aiprep-repo",
                type=Path,
                help="b2aiprep clone with the release tag (default: the one this script is in)",
            )
            p.add_argument(
                "--validate",
                action="store_true",
                help="validate every entity with fairscape-models",
            )
            p.add_argument(
                "--fairscape-models",
                type=Path,
                metavar="DIR",
                help="with --validate: unpacked fairscape-models to use instead of the installed one",
            )
            p.add_argument(
                "--store",
                action="store_true",
                help="also copy the public outputs to <release>/stage1/<crate>/, where stage 2 and "
                "umbrella.py read them by default",
            )
    a = ap.parse_args()
    cfg = load_config(a.release)
    if a.crate not in cfg["crates"]:
        sys.exit(f"unknown crate {a.crate}; one of {', '.join(cfg['crates'])}")
    host = cfg["crates"][a.crate]["host"]
    if a.cmd == "snapshot" and host != "synapse":
        ap.error(f"{a.crate} is hosted on {host}; snapshot is for Synapse crates")
    if a.cmd == "build":
        if a.fairscape_models and not a.validate:
            ap.error("--fairscape-models is only used with --validate")
        if a.sha256sums and host != "physionet":
            ap.error(f"--sha256sums is for PhysioNet crates; {a.crate} is hosted on {host}")
    cfg["out_dir"] = a.out
    if a.cmd == "snapshot":
        return cmd_snapshot(cfg, a.crate)

    cfg.update(
        tree=a.tree,
        sha256sums=a.sha256sums,
        b2aiprep_repo=a.b2aiprep_repo or Path(__file__).resolve().parent,
    )
    local = {r["path"]: {**r, "size_bytes": int(r["size_bytes"])} for r in read_tsv(a.manifest)}
    b = Builder(cfg, a.crate)
    rows = b.build(local)
    out, report = write_outputs(b, rows)
    if a.validate:
        import_fairscape_models(a.fairscape_models)
    write_build_record(out / "stage1_build_record.json", "stage1 build", vars(a))
    if a.store:
        print(f"stored for stage 2: {store_outputs(cfg, a.crate, out, a)}")
    print(
        f"{a.crate}: {report['released_files']} files, entities {report['entities']}, "
        f"checksums {report['dataset_and_software_with_checksum']}, {len(report['warnings'])} warnings -> {out}"
    )
    if a.validate:
        errors = validate(b.entities, a.fairscape_models)
        print(
            f"fairscape-models validation: {len(b.entities) - len(errors)}/{len(b.entities)} entities pass"
        )
        for err in errors[:15]:
            print("  " + err)
        return 1 if errors else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
