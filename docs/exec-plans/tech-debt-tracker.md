# Tech debt tracker

Known limitations and follow-ups. Move an item to Resolved when it is fixed, with the test that
covers it.

## Open

| Description | Impact | Proposed resolution | Location | Priority |
|---|---|---|---|---|
| `deliver` continues when the delivery key can list or read the source bucket | It prints a warning and records the result in the receipt, but still writes the delivery and exits 0 | Stop with an error before the first write unless both probes are denied | `src/ray_video_labels/release.py`, `deliver` and `check_isolation` | High |
| `deliver` checks the delivered manifest by size only, and does not look for other objects under the delivery prefix | A manifest with the same size and different content passes, although the output says all checksums are verified; objects already under the prefix are not reported | Read the manifest back and compare its SHA-256; compare the listed keys with the manifest | `src/ray_video_labels/release.py`, `deliver` | Medium |
| `upload` accepts several files with the same name in one call | They map to one key: the last file replaces the others, and the output counts all of them as uploaded | Reject duplicate file names before the first upload | `src/ray_video_labels/cli.py`, `cmd_upload` | Medium |
| `release` reuses an unfinished version that another labeling run left | Files from the earlier run stay under the release prefix; the manifest does not list them, so they are not delivered | Reuse an unfinished version only for the same run, or use the next version number | `src/ray_video_labels/release.py`, `create_release` | Low |
| A clip whose sampled frames differ in size fails the whole labeling job | The clip is not recorded with `status = error`, and resuming fails on it again | Build the complete row before appending any column, so the clip is recorded as an error | `src/ray_video_labels/pipeline.py`, `decode_batch` | Low |
| Nothing prevents two `label` commands with the same `--run-id` at the same time (found by reading the code, not reproduced) | Both could label the same clips; the duplicate check would then refuse the run | Allow one active writer per run, or document the restriction | `src/ray_video_labels/pipeline.py`, `run_labeling` | Low |
| The resume command in the README FAQ omits the required `--prefix`, and `docs/commands.md` omits `show --limit` and `demo --examples` | The FAQ command fails as written; two options appear only in `--help` | Add `--prefix` to the FAQ command and both options to the reference | `README.md`, `docs/commands.md` | Low |

## Resolved

None yet.
