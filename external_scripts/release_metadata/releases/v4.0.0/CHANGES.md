# Changes to the v4.0.0 crates

## First build (2026-10-30 to 2026-11-19)

The first deposit folder: the four dataset crates and the umbrella crate, built with the versions in
`built_with.json`. Commit `3c5efba`, the first commit of the builder (`feat/release-metadata-builder`, b2aiprep
PR #376), rebuilds those files byte for byte. That commit stores no stage-1 outputs, so running it needs the
released trees.

## This version (2026-12-03)

These are the only differences between the crates this folder builds now and the first build. Each
`manifest.tsv` and `recordings_by_task.tsv` is unchanged.

| Change | Crates | Before | Now |
|---|---|---|---|
| Authors who also ran release steps carry their name parts | all four and the umbrella (Jordan Wilke); the adult crates and the umbrella (Satrajit Ghosh) | the Person entity had only `name` | adds `givenName` and `familyName` from `authors.json` |
| The recording-review PPG model, whose revision was not recorded, links to its repository | adult registered, adult controlled | `url` and `contentUrl` were Hugging Face revision paths built from the text "not recorded by the review run" | `https://huggingface.co/CameronChurchwell/ppgs` |
| Citations name the authors of the DOI they cite | all four, and the copies of their root entities in the umbrella | `citation`: first and last author only ("Bensoussan, Y., ... Ghosh, S."); `citeAs`: BibTeX with the 134 authors of `authors.json` in every crate | registered crates: PhysioNet's citation and BibTeX for the version, verbatim (PhysioNet's author list: 121 adult, 120 pediatric); controlled crates: the first 19 authors of `authors.json`, "...", the last (APA 7), and `citeAs` unchanged |

The crates' `author` list has not changed: the 134 authors of the Synapse DOI records, in the same order,
with the spelling in `authors.json`. Only the citations of the PhysioNet datasets follow PhysioNet's list, so
that each citation matches the DOI record it cites.

Known difference: the Synapse DOI records spell one author "Payne, Phillip"; the author workbook and
PhysioNet spell it "Payne, Philip", and so do the crates, including the controlled crates' citations. The
Synapse records are to be corrected.
