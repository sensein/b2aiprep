# Inputs of the release RO-Crate builder

Every input the crates are built from, what it holds, how it was made, and whether it is public. "In the repo" means
under `releases/<version>/` unless a path says otherwise. Paths below are for `releases/v4.0.0/`.

## What you can change and rebuild from this repository alone

Stage 2 and `umbrella.py` read only files in this repository: the release folder, including the stage-1 outputs
stored in `stage1/<crate>/`. To fix the text, authors, keywords or formatting of a published crate:

1. edit the file that holds it (table below);
2. `python -I stage2.py <crate> --release releases/v4.0.0 --out <work>` for **every** crate, changed or not: the
   umbrella reads all four from `<work>`;
3. `python -I umbrella.py --release releases/v4.0.0 --out <work> --deposit <deposit>`.

`README.md` ("Changing a published crate without the data") has the full steps and what a good run prints. Two
things to know before editing `crate_text/`: text shared by several crates is repeated in each crate's file, so a
fix goes into every file that has it; and the files are extracted from an internal review file, so a change made
only here is overwritten at the next extraction (make it in the review file too).

Changing what stage 1 derives from the data (file lists, checksums, table schemas, software, models, processing
steps) needs the released trees; see "Inputs that are not in the repository".

## In the repository

| Input | What it represents | How it was made | Public |
|---|---|---|---|
| `crate_text/<crate>.json` | each crate's descriptive text: name, description, license, access conditions, ethics, funding, MeSH terms and the other root fields; one value per field, `null` = not set | reviewed by the release team field by field in an internal review file, then extracted with `internal/extract_release_inputs.py` (values only) | yes: every value is published in the crate |
| `crate_text/<crate>.json` `citation`, `citeAs` (registered crates) | PhysioNet's citation and BibTeX for the dataset version, which name the authors of the DOI's record (PhysioNet's list) | copied verbatim from the PhysioNet version page ("When using this resource, please cite" and "Copy BibTeX") | yes |
| `authors.json` | authors in published order: given and family name, ORCID, department, institution | extracted with `internal/extract_release_inputs.py` from the consortium's author workbook (five columns read; the workbook's e-mail column is never read) | yes |
| `ror_affiliations.json` | author institution → ROR organizations | `ror_lookup.py` (ROR "chosen" matches), plus `manual` entries resolved by hand, then reviewed | yes |
| `mesh_labels.json` | NLM's label for each MeSH descriptor the crate text names; stage 2 checks the names against them | `fetch_mesh_labels.py` | yes |
| `release.json` | per crate: version, host, PhysioNet base URL or Synapse DOI snapshot, ID prefix, publication date; participant-folder layout; descriptions of top-level files; files never opened (`restricted`); field-map tag | written by hand from the published datasets (PhysioNet version pages, Synapse DOI snapshots) and the release's folder layout | yes |
| `software.json` `software` | software that made the release: version, description, URL, PyPI file and its SHA-256, author | versions of the release environment, entered by hand; `content_url`, `sha256` and missing authors filled from PyPI by `fetch_pypi_hashes.py`; entries not on PyPI (b2aiprep at its tag, the recording-review senselab build) by hand | yes |
| `software.json` `models` | models used by the release steps: Hugging Face repository and commit, or a URL; weight-file SHA-256 where one file holds the weights | revisions from the model cache the release ran with and, for the recording-review models, from that run's per-recording provenance records; Hugging Face weight hashes by `fetch_model_hashes.py`; the SQUIM checkpoint hash and the Ollama digests by hand from the files and records of the run | yes |
| `provenance.json` `computations` | one processing step per step of b2aiprep's `RELEASE.md` at the release tag: what it ran, with which software and models, on which inputs, producing which released files | written by hand from `RELEASE.md` and the release scripts | yes |
| `provenance.json` `release` | release tag, date range of each step, who ran each step | dates from the release run logs; written by hand | yes |
| `provenance.json` `agents` | the people (ORCID) and organization (ROR) that ran the steps | written by hand | yes |
| `provenance.json` `unreleased` | inputs and intermediates that are not released (REDCap export, source audio, release configuration, recording-review output, the tree before de-identification, feature files, quality metrics, the de-identified registered tree), each with a SHA-256 | SHA-256 of the REDCap export file itself; for the others, SHA-256 of a checksum manifest of the internal tree, made with `internal/derive_unreleased_hashes.py` (`internal/README.md` says exactly what each hash covers) | the hashes are; the files and manifests are not (see `internal/`) |
| `umbrella.json` | the umbrella crate's text: name, description, keywords, license, access, publisher, which fields it copies from the parts, which parts | written by the release team | yes |
| `built_with.json` | Python, package and tool versions the deposited v4.0.0 crates were built with | from the build records of those runs | yes |
| `stage1/<crate>/entities.json` | the crate's entities before stage 2: every released file (or, for the participant folders of controlled crates, the file groups), table schemas, software, models, steps | `stage1.py build --store` on the released tree | yes: all of it is published in the crate |
| `stage1/<crate>/manifest.tsv.gz` | every released file: path, size, SHA-256, MD5, download URL, Synapse ID and version; published next to the crate as `manifest.tsv` | `stage1.py build --store` (gzipped; byte-identical to the published `manifest.tsv` once unpacked) | yes; controlled paths carry the released pseudonymous participant IDs, as the Synapse project does |
| `stage1/<crate>/recordings_by_task.tsv` | controlled crates: recordings and participants per task | `stage1.py build --store` | yes |
| `stage1/<crate>/report.json` | stage 1's checks: counts, host comparison, column-order checks, warnings | `stage1.py build --store` | yes |
| `stage1/build_records.json` | per crate, what stage 1 ran with (Python, packages, builder commit); local paths left out | `stage1.py build --store` | yes |
| field map | descriptions of the columns in the participant-folder tables and sidecars | `src/b2aiprep/prepare/resources/bids_field_organization.csv` at the tag in `release.json`, read with `git show` | yes |

## Inputs that are not in the repository

Needed only to rerun stage 1, which derives the entities from the data.

| Input | What it is | How to get it | Access |
|---|---|---|---|
| released tree | the files of the published dataset | PhysioNet download (registered crates); Synapse download of the DOI snapshot's files (controlled crates) | PhysioNet credentialed access; Synapse controlled access |
| checksum manifest | path, size, SHA-256 and MD5 of every file in the tree | `tree_checksums.py <tree> <prefix>` | made from the tree |
| `SHA256SUMS.txt` | PhysioNet's checksums of the published version; stage 1 stops if the tree differs | PhysioNet version page | PhysioNet credentialed access |
| Synapse snapshot listing | path, Synapse ID and version, MD5 and size of every file in the DOI snapshot | `stage1.py snapshot <crate>` with a Synapse token in `SAGE_PAT` | Synapse controlled access |

## Internal inputs

Made by the release team from files that are not public. The code is in `internal/`; its inputs stay internal.

| Output (public) | Internal input | Why it is not public |
|---|---|---|
| `crate_text/<crate>.json` | the review file with, per field, the question, evidence, reviewer notes and the value | it cites e-mails, consent documents and internal notes |
| `authors.json` | the consortium's author workbook | it holds personal e-mail addresses |
| `unreleased` SHA-256s in `provenance.json` | checksum manifests of the internal trees (source audio, the tree before de-identification and its feature files, the de-identified registered tree, the recording-review output, the release configuration) | the paths in the source-audio and pre-de-identification manifests carry original participant identifiers; the others list internal release material |
