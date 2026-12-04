# Code Review App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local web app to check the proposed code of each sighting and save the answers in `proposed_codes.csv`.

**Architecture:** `scripts/review_codes.py` serves one HTML page and a small JSON API with `http.server`. The save rules move from `add_code_video.py` into `moecodes.codes`, so the app and the dataset script use the same rules.

**Tech Stack:** Python standard library (`http.server`, `json`, `csv`), OpenCV for the crops, plain HTML and JavaScript.

**Spec:** `docs/superpowers/specs/2026-12-04-code-review-app-design.md`

## Global Constraints

- No new dependencies.
- `proposed_codes.csv` keeps its columns `video_id, sighting, kind, code, proposal, proposal_score` and gets one more column, `checked` (`true` or `false`).
- Kinds: `code`, `unreadable`, `no_card`. A `code` row has a code that matches `[A-Z0-9]{3}-[A-Z0-9]{4}-[A-Z0-9]{3}-[A-Z0-9]{3}`. Other rows have an empty code.
- Prose in Simplified Technical English. Keep everything minimal.

## Review Focus

- A wrong answer (bad kind, bad code) must not reach the CSV: the server refuses it with HTTP 400.
- A crash during a save must not leave a half-written CSV: write a temporary file, then replace.
- A box that is partly outside the frame must still give a crop.
- An old `proposed_codes.csv` without `checked` must load, with all rows unchecked.

---

### Task 1: Shared save rules

**Files:**
- Create: `src/moecodes/codes.py`
- Modify: `scripts/add_code_video.py` (use `moecodes.codes`)
- Test: `tests/test_codes.py`

**Interfaces:**
- Produces: `KINDS: set[str]`, `CODE_PATTERN: re.Pattern`, `check_row(kind: str, code: str) -> None` (raises `ValueError`).

- [ ] Test `check_row`: accepts `("code", "J4J-RNBW-KZ7-MT9")` and `("no_card", "")`; raises for a wrong kind, for `("code", "J4JRNBW")` and for `("unreadable", "J4J-RNBW-KZ7-MT9")`.
- [ ] Implement, and make `check_codes` in `add_code_video.py` call `check_row`. The existing tests of `add_code_video` still pass.
- [ ] Commit.

### Task 2: Review server and page

**Files:**
- Create: `scripts/review_codes.py`
- Test: `tests/test_review_codes.py`
- Modify: `README.md`, `CLAUDE.md` (one command line each)

**Interfaces:**
- `load_rows(path: Path) -> list[dict[str, str]]`: adds `checked=false` when the column is missing.
- `save_answer(path: Path, sighting: int, kind: str, code: str) -> None`: checks with `check_row`, sets `checked=true`, writes atomically.
- `card_crop(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray`: clips the box to the frame.
- HTTP: `GET /` page, `GET /api/sightings` rows plus frame numbers, `GET /crop/<frame>/<index>.jpg` JPEG crop, `POST /api/answer` JSON `{sighting, kind, code}` (400 on a `ValueError`).

- [ ] Tests: `save_answer` writes kind, code and `checked=true` and keeps the other rows; `save_answer` raises for a bad code and leaves the file unchanged; `load_rows` on a file without `checked`; `card_crop` with a box partly outside the frame.
- [ ] Implement. Page keys: Enter keeps the code and goes next, U `unreadable`, N `no_card`, left and right arrows move. Code field adds the dashes and shows a format error. Click a crop to see it large; a button turns it 180°. Show "checked / total".
- [ ] Run the app on `data/codes/XI9Tpc6BCfs` and check one save by hand with the API.
- [ ] Add the command to `README.md` and `CLAUDE.md`. Commit.
