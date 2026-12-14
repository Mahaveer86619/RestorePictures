# Code layout

```
restorepictures/
  config.py          paths and Options, the single source of settings
  cli.py             argument parsing only
  pipeline.py        orchestration; owns no algorithms
  io/
    ingest.py        PDF and image files in, BGR arrays out
    writer.py        encode/decode, works around imwrite on Windows
  analysis/
    detect.py        is this a bed scan, and where are the prints on it
    damage.py        fine mask and region mask
  repair/
    tonal.py         dust, fade, contrast, sharpen, denoise
  review/
    page.py          local server for the mask editor
    assets/editor.html
tests/               pytest, no fixtures on disk
```

The split follows how far each stage can be trusted. `io` is mechanical,
`analysis` is heuristic and expected to be corrected by hand, `repair` is
conservative arithmetic, and `review` exists because `analysis` is heuristic.

`pipeline.py` calls into the others and decides nothing itself beyond ordering.
Adding a stage means adding a module and one call there, not editing the CLI.

## Directories

| Directory | Contents | Tracked |
| --- | --- | --- |
| `raw-input/` | scans, untouched | no |
| `processed-output/` | restored images, auto masks, overlays, staged pairs | no |
| `masks/` | hand-edited masks | no |

`masks/` is deliberately separate from `processed-output/`. Reprocessing
overwrites everything in the output directory, and hand-corrected masks are the
one artefact that must survive that.

## The review loop

```
process  ->  auto mask in processed-output/
review   ->  edit it in the browser, saved to masks/
process  ->  prefers masks/, reports "used hand-edited mask"
stage    ->  image/mask pairs named for IOPaint
```

`--ignore-masks` forces the auto mask back for comparison. In the editor,
"Reset to auto" does the same for one photo.

## Testing

`pytest tests -q`. Fixtures synthesise a print and a bed scan in memory, so the
suite needs no photographs and no network.

The detection tests pin two regressions worth keeping pinned: a cropped print
must not be split again, and bright content at the edge of a print must survive
cropping. The second one cost a third of a photograph before it was caught.
