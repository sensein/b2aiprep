# Changes to the v4.0.0 crates

## First build (2026-10-30 to 2026-11-19)

The first deposit folder: the four dataset crates and the umbrella crate, built with the versions in
`built_with.json`. Commit `3c5efba` on the builder's first branch rebuilds those files byte for byte. That
commit stores no stage-1 outputs, so running it needs the released trees.

## This version (2026-12-03)

These are the only differences between the crates this folder builds now and the first build. Each
`manifest.tsv` and `recordings_by_task.tsv` is unchanged.

| Change | Crates | Before | Now |
|---|---|---|---|
| Authors who also ran release steps carry their name parts | all four and the umbrella (Jordan Wilke); the adult crates and the umbrella (Satrajit Ghosh) | the Person entity had only `name` | adds `givenName` and `familyName` from `authors.json` |
| The recording-review PPG model, whose revision was not recorded, links to its repository | adult registered, adult controlled | `url` and `contentUrl` were Hugging Face revision paths built from the text "not recorded by the review run" | `https://huggingface.co/CameronChurchwell/ppgs` |
| `citation` names the same authors as `citeAs` | all four, and the copies of their root entities in the umbrella | first and last author only: "Bensoussan, Y., ... Ghosh, S." | the first 19 authors of `authors.json`, "...", the last (APA 7), filled in by stage 2 from the `{authors}` slot in `crate_text/<crate>.json` |

The author list itself has not changed. It is the 134 authors of the Synapse DOI records, in the same order,
with the spelling in `authors.json`.
