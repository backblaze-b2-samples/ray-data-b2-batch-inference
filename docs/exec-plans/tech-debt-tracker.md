# Tech debt tracker

Known limitations and follow-ups. Move an item to Resolved when it is fixed, with the test that
covers it.

## Open

None.

## Resolved

| Description | Resolution | Covering test |
|---|---|---|
| `deliver` continued when the delivery key could list or read the source bucket | Stops with a configuration error (exit 2) before the first write unless both probes are denied | `tests/test_release.py::test_deliver_stops_before_writing_when_the_delivery_key_reaches_the_source` |
| `deliver` checked the delivered manifest by size only, and did not look for other objects under the delivery prefix | Refuses a delivery prefix holding objects outside the release before writing; reads the manifest back and compares its SHA-256; checks the prefix then holds exactly the release | `tests/test_release.py::test_deliver_refuses_a_delivery_prefix_holding_other_objects`, `tests/test_release.py::test_deliver_reads_the_manifest_back_and_compares_its_checksum` |
| `upload` accepted several files with the same name in one call | Rejects duplicate file names before the first upload (the same file named twice counts once) | `tests/test_cli_b2.py::test_upload_rejects_two_files_with_the_same_name` |
| `release` reused an unfinished version that another labeling run left | Reuses an unfinished version only when every file in it belongs to this run; otherwise takes the next version number | `tests/test_release.py::test_release_reuses_an_unfinished_version_only_for_the_same_run` |
| A clip whose sampled frames differed in size failed the whole labeling job | `decode_batch` builds the complete row before appending, so the clip is recorded with `status = error` | `tests/test_pipeline.py::test_a_clip_with_frames_of_different_sizes_is_an_error_row` |
| Nothing prevents two `label` commands with the same `--run-id` at the same time | Documented: one `label` per run id at a time (README Limits and FAQ, `docs/commands.md`); the duplicate check refuses a run labeled twice | Documentation only |
| The README FAQ resume command omitted `--prefix`; `docs/commands.md` omitted `show --limit` and `demo --examples` | Added `--prefix` to the FAQ command and both options to the reference | Documentation only |
