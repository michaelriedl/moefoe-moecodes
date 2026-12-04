# Design: web app to check the proposed codes

Date: 2026-12-04

## Intent

`scripts/propose_codes.py` proposes a code for each sighting. The user must check each proposal. A
CSV editor and the 8-crop contact sheets make this slow (user). A small local web app makes the
check fast. CVAT stays the tool for the code line polygons (user decision).

## Approaches

- **Standard library server and one HTML page (selected).** No new dependencies.
- Flask or Gradio: a new dependency that this job does not need.
- A CSV editor with the contact sheets: the current way, too slow.

## Design

- `scripts/review_codes.py <video_out_dir> [--host H] [--port P]` starts a local web server and
  prints the URL. The listen address is an option, for access over Tailscale.
- The page shows one sighting at a time: the proposed code, its score, and the card crops of all
  frames of the sighting in a grid that scrolls. A click shows a crop large. A button turns it 180°.
- The code field adds the dashes and marks text that does not match the 3-4-3-3 format.
- Keys: Enter keeps the code and goes to the next sighting, U marks `unreadable`, N marks
  `no_card`, the arrow keys go to the previous or the next sighting.
- Each answer goes into `proposed_codes.csv` at once. A new column `checked` records the checked
  sightings, so the user can stop and continue. The page shows the progress.
- The save rules are the same as in `add_code_video.py`: a valid kind, a 3-4-3-3 code for `code`,
  and an empty code for the other kinds.

## Calls made by Claude

- The branch starts from `code-reader-design` (PR #14), because the tool needs its files.
- The progress is a `checked` column in `proposed_codes.csv`, not a separate file.
