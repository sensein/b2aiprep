# Release RO-Crate builder

Builds the RO-Crates for one Bridge2AI-Voice release, after the release is published:

- one crate per published dataset: adult and pediatric, each in a registered tier (PhysioNet, feature-only) and a
  controlled tier (Synapse, audio);
- an umbrella crate that links the four, staged with them as one deposit folder.

The crates describe every released file (size, SHA-256, MD5, download URL), the tables' columns (from the data
dictionaries in the release and the b2aiprep field map), the software and models, and one computation per release
step. First used for the October 2026 release (adult 4.0.0, pediatric 2.0.0, b2aiprep 4.0.0).

The code is release-independent. Everything that changes per release is in `releases/<version>/`: what differs
between crates is in each crate's own text file (`crate_text/<crate>.json`) and the umbrella's `umbrella.json`;
what the crates share (authors, software, models, pipeline steps) is defined once and tagged with the cohorts and
tiers it applies to. Every local location (dataset tree, work folder) is a command-line option. The build reads no
cache and needs no network, except for the optional datasheets.

**What needs the data.** Stage 1 reads the released trees, so rerunning it needs the dataset (PhysioNet credentialed
access for registered crates; Synapse controlled access and a token for controlled crates). Its public outputs are
stored in `releases/<version>/stage1/`, so stage 2 and the umbrella run from this repository alone: anyone can fix
the text, authors or formatting of a crate and rebuild it. `INPUTS.md` lists every input, how it was made and
whether it is public; `internal/` holds the scripts that made the inputs derived from internal files.

Run the scripts from this folder (`external_scripts/release_metadata/`), with Python's `-I`.

## Files

| File | Holds |
|---|---|
| `stage1.py` | per crate: file manifest, Dataset/Schema/Software/MLModel/Computation entities, checks against the host |
| `stage2.py` | per crate: root Dataset from the crate text, authors, MeSH terms, full-crate validation |
| `umbrella.py` | umbrella crate and the deposit folder; optionally datasheets and AI-Ready reviews |
| `tree_checksums.py` | checksum manifest (path, size, SHA-256, MD5) of a tree; input to stage 1 |
| `fetch_pypi_hashes.py`, `fetch_model_hashes.py`, `fetch_mesh_labels.py`, `ror_lookup.py` | lookups redone when preparing a new release (PyPI file hashes, model weight hashes, MeSH labels, ROR IDs); the build itself reads only their stored results |
| `common.py` | release config loading, build records |
| `INPUTS.md` | every input: what it represents, how it was made, public or not |
| `internal/` | scripts that made `crate_text/`, `authors.json` and the unreleased SHA-256s from internal files (inputs not public) |
| `releases/<version>/crate_text/<crate>.json` | the crate's descriptive text: one value per field (null = not set), in the order the crate lists them |
| `releases/<version>/authors.json` | authors in published order: given and family name, ORCID, department, institution |
| `releases/<version>/mesh_labels.json` | NLM label of each MeSH descriptor the crate text names (stage 2 checks names against it) |
| `releases/<version>/release.json` | the crates (version, host, base URL or Synapse snapshot, ID prefix, date), participant-folder layout, file descriptions, field-map ref |
| `releases/<version>/software.json` | software (version, author, URL, PyPI file and checksum) and models (Hugging Face repo, revision and weight-file checksum, or a URL); each entry names the cohorts and tiers it applies to. `check_installed: true`: stage 1 warns if the package is installed where it runs at a different version (not installed is fine) |
| `releases/<version>/provenance.json` | one computation per step of b2aiprep's `RELEASE.md` at the release tag, plus the unreleased inputs (with their SHA-256s); per-crate values are keyed by `<cohort>_<tier>`, cohort or tier |
| `releases/<version>/umbrella.json` | release-level name, description, keywords, license, access text |
| `releases/<version>/ror_affiliations.json` | author institution → ROR organizations (from `ror_lookup.py`, reviewed) |
| `releases/<version>/CHANGES.md` | how the crates this folder builds differ from the crates first deposited for that release |
| `releases/<version>/built_with.json` | Python, package and tool versions that release's crates were built with |
| `releases/<version>/stage1/<crate>/` | stage 1's public outputs (`entities.json`, `manifest.tsv.gz`, `recordings_by_task.tsv`, `report.json`, build record), written by `stage1.py build --store`; stage 2 and the umbrella read them by default |

## Environment

```sh
python -m venv <env> && <env>/bin/pip install -r requirements.txt
```

Requirements are minimum versions: build with the newest available. Stage 1, stage 2 and `umbrella.py` each write
a build record (`*_build_record.json`: Python, package versions, this repository's commit, options, and for the
umbrella the datasheet tools and how the run ended), so the versions used are always on record. To reproduce a published crate exactly, use the versions in `releases/<version>/built_with.json`:
a newer fairscape-models can change the crate's `@context`.

The field map is read with `git show <tag>:<path>` from the b2aiprep clone this folder sits in (or
`--b2aiprep-repo`), so the clone needs the release tag (`git fetch --tags`).

## Placeholders

Stage 1 writes three placeholders that stage 2 and the umbrella fill from `release.json`:

| Placeholder | Filled with | When unset |
|---|---|---|
| `ROOT_CRATE_ID` | the crate's `id_prefix` | always set |
| `CRATE_DEPOSIT_URL` | `deposit_url`; `""` means paths relative to the crate file (`manifest.tsv`) | stays, listed in `stage2_report.json` |
| `UMBRELLA_CRATE_ID` | `umbrella_id` (the umbrella's DOI once it has one) | stays, listed in the reports |

## Changing a published crate without the data

1. Edit the release folder: `crate_text/<crate>.json` (text), `authors.json`, `umbrella.json`, `software.json` or
   `provenance.json` text fields. Changes to `software.json`/`provenance.json` reach the crates only through
   stage 1, so they need the data (next section).
2. `python -I stage2.py <crate> --release $R --out $W/out` for each crate (reads `releases/<version>/stage1/<crate>/`).
3. `python -I umbrella.py --release $R --out $W/out --deposit $W/deposit`. It checks that each staged
   `manifest.tsv` and `recordings_by_task.tsv` has the SHA-256 its crate states.
4. Optionally the human-readable files: `umbrella.py ... --datasheets <fairscape-artifacts>`, or run
   `fairscape-artifacts all <crate folder> --network` yourself on a copy of the deposit.

## Building the crates of a published release

Below, `R=releases/v4.0.0` and `W` is a work folder outside the dataset trees.

1. **Get the dataset.** PhysioNet crates: the published version's files and its `SHA256SUMS.txt` (credentialed
   access). Synapse crates: the files of the DOI snapshot, and a Synapse personal access token in `SAGE_PAT`.
2. **Checksum each tree** (read only; writes `<prefix>.tsv` and `<prefix>.summary.json`):
   `python -I tree_checksums.py <tree> $W/checksums/<crate> --threads 16`
3. **Synapse snapshot** (controlled crates only; read-only queries):
   `python -I stage1.py snapshot <crate> --release $R --out $W/out`
4. **Stage 1** per crate. It stops if the local tree differs from the host listing.
   ```sh
   python -I stage1.py build <crate> --release $R --out $W/out --tree <tree> \
       --manifest $W/checksums/<crate>.tsv [--sha256sums SHA256SUMS.txt] --validate [--store]
   ```
   Check `$W/out/<crate>/report.json` (warnings, column checks, files without a generating step). `--store` also
   copies the public outputs to `$R/stage1/<crate>/`; commit them so the crates can be rebuilt without the data.
5. **Stage 2** per crate: `python -I stage2.py <crate> --release $R --out $W/out --stage1 $W/out`. Check
   `stage2_report.json`. Without `--stage1` it reads the outputs stored in `$R/stage1/`.
6. **Umbrella and deposit folder:**
   `python -I umbrella.py --release $R --out $W/out --stage1 $W/out --deposit $W/deposit`.
   With `--datasheets <fairscape-artifacts>` (and optionally `--fairscape-cli <fairscape-cli>`) it also writes each
   crate's datasheet, preview, evidence graph and AI-Ready review. The review needs the network; `--no-review`
   leaves it out. Only run this once the crate text is final. A crate whose DOI checks fail is run up to 3 times in all.

Crate IDs: `ark:59853/b2ai-voice-<cohort>-<tier>-<version>`. Files the crates describe are named by their path
relative to the crate's `ro-crate-metadata.json`. `UMBRELLA_CRATE_ID` stays a placeholder until `umbrella_id` is
set in `release.json`.

## Preparing a new release

Copy `releases/<previous>/` to `releases/<new>/` and edit it:

- `release.json`: versions, Synapse snapshots, PhysioNet base URLs, ID prefixes, dates, field-map ref;
- `crate_text/<crate>.json`: each crate's text; `authors.json`: the author list;
- `software.json`: versions, PyPI file names, model revisions;
- `provenance.json`: the `release` block (tag, dates, who ran each step) and any step that changed;
- `umbrella.json`: name, description, version.

Then redo the lookups (network; results are stored in the release folder):

- `python -I fetch_pypi_hashes.py --release releases/<new> --cache-dir <dir>`;
- `python -I fetch_model_hashes.py --release releases/<new>` (set `HF_TOKEN` for gated repositories);
- `python -I fetch_mesh_labels.py --release releases/<new>` (writes `mesh_labels.json`);
- `python -I ror_lookup.py --release releases/<new> --cache-dir <dir>`. Resolve everything under `unmatched` in
  `manual` and rerun.

Then build every crate from the data (above) with `stage1.py build --store`, and commit the release folder.
