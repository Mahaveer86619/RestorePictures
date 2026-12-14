# RestorePictures

Takes flatbed scans of old family photographs, finds each print on the scanner
bed, straightens and crops it, then applies conservative tonal repair.

Input lands in `raw/` straight from Epson Scan 2. Output goes to `processed/`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Use

```powershell
# restore everything in raw/
.\.venv\Scripts\python.exe -m restorepictures process

# see what a scan actually contains before processing it
.\.venv\Scripts\python.exe -m restorepictures inspect raw\scan.pdf

# write a before/after strip to judge a setting
.\.venv\Scripts\python.exe -m restorepictures compare raw\scan.pdf
```

Useful flags on `process`:

| Flag | Effect |
| --- | --- |
| `--format jpg --quality 92` | JPEG out instead of PNG |
| `--no-split` | keep the whole bed, skip photo detection |
| `--no-dust` / `--no-fade` | turn off a repair step |
| `--contrast` / `--sharpen` | opt in; both are harsh on damaged prints |
| `--denoise` | slow, only for genuinely grainy scans |

## What it does and does not fix

Geometry and mild tonal problems are handled well: locating prints on the bed,
deskewing, cropping, dust specks, fading and colour casts. Fine damage —
specks, scratches, dye spots — is inpainted directly.

Mould is detected but **not** repaired. It is written out as a mask for a
learned inpainter instead, because classical inpainting smears across areas that
large. See [docs/ai-handoff.md](docs/ai-handoff.md).

Architecture and scanning guidance live in [docs/](docs/README.md).

## Output

`process` writes three files per photo:

| File | Purpose |
| --- | --- |
| `<stem>.png` | restored image |
| `<stem>_mask.png` | mould mask, white means fill — feed to LaMa |
| `<stem>_overlay.jpg` | review: red region damage, yellow fine damage |

Check damage before committing to a run:

```powershell
.\.venv\Scripts\python.exe -m restorepictures analyse raw\*.png
```

Re-run with a hand-corrected mask:

```powershell
.\.venv\Scripts\python.exe -m restorepictures process --masks processed
```
