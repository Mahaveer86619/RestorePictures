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
deskewing, cropping, dust specks, fading and colour casts.

It does **not** repair heavy physical damage. Mould, fungus, water staining and
emulsion loss need masked inpainting, which is not built yet — see
[docs/roadmap.md](docs/roadmap.md).

Architecture and scanning guidance live in [docs/](docs/README.md).
