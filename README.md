# RestorePictures

Takes flatbed scans of old family photographs, finds each print on the scanner
bed, straightens and crops it, repairs fine damage, and marks up the mould for a
learned inpainter to finish.

```
raw-input/  ->  process  ->  review  ->  process  ->  stage  ->  IOPaint
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Use

```powershell
# restore everything in raw-input/
.\.venv\Scripts\python.exe -m restorepictures process

# paint the mask by hand in a browser, saved to masks/
.\.venv\Scripts\python.exe -m restorepictures review

# re-run; hand-edited masks win
.\.venv\Scripts\python.exe -m restorepictures process

# lay out image/mask pairs for the inpainter
.\.venv\Scripts\python.exe -m restorepictures stage
```

Other commands: `analyse` for a damage report, `inspect` for what is inside a
scan file, `compare` for a before/after strip.

Useful flags on `process`:

| Flag | Effect |
| --- | --- |
| `--format jpg --quality 92` | JPEG out instead of PNG |
| `--ignore-masks` | use auto masks even where edited ones exist |
| `--no-split` | keep the whole page, skip photo detection |
| `--no-dust` / `--no-fade` / `--no-repair` | turn a step off |
| `--contrast` / `--sharpen` | opt in; both are harsh on damaged prints |
| `--denoise` | slow, only for genuinely grainy scans |

## Directories

| Directory | Contents |
| --- | --- |
| `raw-input/` | scans straight from Epson Scan 2 |
| `processed-output/` | restored images, masks, overlays, staged pairs |
| `masks/` | hand-edited masks, preferred over auto ones |

None of the three are tracked — the photographs stay out of git.

## What it fixes, and what it does not

Handled here: locating prints on the bed, deskewing, cropping, dust specks,
scratches, dye spots, fading and colour casts.

Not handled here: mould, water staining and emulsion loss. Those are detected
and written out as a mask, because classical inpainting smears across areas that
large. A learned model finishes the job — see
[docs/local-models.md](docs/local-models.md) for what runs on a GTX 1080 Ti and
why the obvious packages do not.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

More in [docs/](docs/README.md).
