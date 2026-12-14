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
.\.venv\Scripts\python.exe -m restorepictures ui
```

Opens the interface: drop in a batch of scans, crop and mark each one, and watch
them restore. The queue stays open, so you can keep adding while it works, and
one sheet holding two photographs can be split into two outputs with **Second
photo**. See [docs/batches.md](docs/batches.md).

There is a command line too:

```powershell
# one scan in, one finished photograph out
.\.venv\Scripts\python.exe -m restorepictures restore
```

That runs everything: crop, damage detection, face protection, local repair,
LaMa inpainting on the GPU box, and GFPGAN on the faces. Finished images land in
`processed-output/final/`.

To correct what the detector got wrong, paint it and run again:

```powershell
.\.venv\Scripts\python.exe -m restorepictures review   # red = damage, green = protect
.\.venv\Scripts\python.exe -m restorepictures restore
```

Useful flags on `restore`:

| Flag | Effect |
| --- | --- |
| `--no-gpu` | local stages only, leave the mould |
| `--no-face` | inpaint, but keep the real damaged face |
| `--face-plugin RestoreFormer` | the other face model |
| `--trim` | trim the paper margin (off by default, see docs/border.md) |
| `--no-protect-faces` | do not auto-protect detected faces |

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
