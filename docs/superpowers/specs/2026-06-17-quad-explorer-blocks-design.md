# Quad Explorer: split the flight into tracking blocks — Design

Date: 2026-06-17
Status: Approved (pending spec review)

## Goal

In the website flight explorer, present the quadrotor flight as **multiple clean
time blocks** instead of one continuous 151 s flight that is only 56% tracked.
Each block is a span of continuous good tracking (split at real dropouts), so
scrubbing and the in-browser free-run operate on valid data, not across long dead
stretches.

## Scope

- **Explorer view only.** Change the export so `flights[]` is a list of tracking
  blocks. No frontend changes (the explorer already iterates `ex.data.flights`
  and supports a multi-flight picker — the Sport Cub `5_22` dataset has 7).
- **Unchanged:** the committed identification dataset (`data/quad_mocap_6_12_26_*.npz`,
  already valid-windows-only), the leaderboard result, and all `site/src/` code.

## The data

Full flight: 151 s, 56% tracked, 61 raw contiguous runs. Splitting at tracking
gaps **> 1.0 s** and dropping blocks **< 1.5 s** yields **~13 blocks**, median ~10 s,
all ≥1.6 s — each a coherent, mostly-tracked time segment. (Brief sub-1 s gaps may
remain inside a block; they stay marked gray and the free-run resets across them,
exactly as today.)

## Change: `models/quadrotor6dof/flight_explorer_export.py`

The fit, window split, per-window scoring, and greybox payload are unchanged. Only
the `flights` assembly changes: one flight → a list of block flights.

### New constants / CLI

- `GAP_SPLIT_S = 1.0`, `MIN_BLOCK_S = 1.5`; CLI `--gap-split-s`, `--min-block-s`.

### New helper: `tracking_blocks(tracked, dt_full, gap_split_s, min_block_s)`

Walk the full-rate `tracked` mask: open a block at the first tracked sample; close
it when tracking has been lost continuously for `> gap_split_s`; the block spans
`[block_start, last_tracked + 1)`. Drop blocks shorter than `min_block_s`. Returns a
list of `(b_start, b_end)` full-rate index ranges.

### New helper: `build_block_flight(...)`

For each `(b_start, b_end)`, build a flight dict that is a **re-based slice** of the
full arrays:

- `name`: `block_{i:02d} [{t0:.0f}-{t1:.0f}s]` where `t0,t1` are the block's absolute
  start/stop in the flight (for context in the dropdown).
- full-rate arrays sliced to `[b_start:b_end]`: `stick_full` (RPM), `tracked_full`.
- display arrays sliced then downsampled by `stride` (= `round(DISPLAY_DT_S/dt_full)`):
  `time` (**re-based: minus the block's first time**, so it starts at 0), `state`,
  `pos` (ENU), `quat` (body→ENU), `euler`, `tracked`.
- `dt = dt_full * stride`, `dt_full` unchanged.
- `segments`: the window triples `(s, e, split)` whose range lies inside `[b_start,
  b_end)` (each window is contiguous-valid, so it falls entirely within one block),
  with `start_s`/`stop_s` **re-based to the block start** and the same per-window
  `scores`. A block with no windows still renders (its splits row is just the bar).

### `export()` wiring

Replace the single `flight = {...}` / `"flights": [flight]` with:
```
blocks = tracking_blocks(tracked, dt_full, gap_split_s, min_block_s)
flights = [build_block_flight(i, b0, b1, ...) for i, (b0, b1) in enumerate(blocks)]
payload["flights"] = flights
```
Print the block count and per-block durations alongside the existing window summary.

## Frontend (no changes — verification only)

The explorer's `#explorer-flight` picker is populated from `ex.data.flights`;
`renderSplitsView` iterates flights; `buildPlaybackTrack` maps over flights;
`rolloutFrom`/`estimateInitialState` operate on the selected `flight()`. All already
handle multiple flights. The block flights are re-based to start at 0, matching the
per-flight time base these functions assume.

## Testing

- **Export unit test** (`models/quadrotor6dof/tests/test_flight_explorer_export.py`,
  extend/replace the existing one): after export, `flights` has **> 1** entry; every
  block has `time[0] == 0`, `len(state) == len(time)`, `len(stick_full) ==
  len(tracked_full)`, a high `mean(tracked_full)` (e.g. ≥ 0.7), and any segment's
  `start_s`/`stop_s` lie within `[0, block_duration]`. The union of all blocks'
  segments equals the full window count (no window dropped or duplicated).
- **Headless re-verification** (puppeteer-core + cached Chromium, as used for the
  explorer fix): the `#explorer-flight` dropdown lists multiple `block_*` options;
  selecting one renders the splits row + quad inspector and a `Quad-GreyBox-OEM`
  free-run with **zero console errors**; the Sport Cub explorer is unaffected.

## Risks

- **A window straddling a block boundary** would be mis-assigned. Mitigated because
  windows come from `_valid_windows` (contiguous-valid runs with no internal gaps),
  and blocks split only at gaps > 1 s, so every window lies fully within one block.
  The test's "union equals full window count" assertion guards this.
- **Time-base mismatch** if a block array were not re-based. Mitigated by re-basing
  `time` and segment `start_s`/`stop_s` to the block start, and a test asserting
  `time[0] == 0` and in-range segment times.
