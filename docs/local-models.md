# Running the last stage locally

Researched December 2026 against the actual target machine, not from memory.
Package versions and dates below were read from PyPI and GitHub at that time.

**Installed and verified on `gpu-desktop` on 14 Dec 2026.** See
[Verified install](#verified-install) at the end for the exact paths, the
numbers it produced, and the commands that work.

## The machine decides most of this

`gpu-desktop`, queried directly:

```
NVIDIA GeForce GTX 1080 Ti, driver 582.78, 11264 MiB, compute_cap 6.1
```

Compute capability **6.1 is Pascal**, and that constrains everything.

**CUDA 13 dropped Pascal.** The driver advertises "CUDA Version: 13.0" — that is
the driver's ceiling, not a statement that CUDA 13 still builds kernels for
sm_61. It does not. Any PyTorch wheel built against CUDA 13 will load and then
fail to find a kernel for this card.

PyTorch Windows wheels available, by CUDA build:

| Build | CUDA | Newest torch for Windows | Pascal |
| --- | --- | --- | --- |
| cu126 | 12.6 | 2.9.1 | yes |
| cu128 | 12.8 | 2.9.1 | yes |
| cu130 | 13.0 | 2.14.1 | **no** |
| cu132 | 13.2 | 2.15.0 | **no** |

So the practical ceiling is **torch 2.9.1 + cu126**. Verify after installing:

```powershell
python -c "import torch; print(torch.cuda.get_arch_list(), torch.cuda.is_available())"
```

`sm_61` must appear in that list. If it does not, the wheel is wrong regardless
of what `is_available()` says.

**Run everything in fp32.** Pascal's fp16 throughput is a small fraction of its
fp32 rate, so half precision is a slowdown here, not a speedup. 11 GB is ample
for LaMa and enough for SD 1.5 class inpainting at fp32; SDXL is not realistic.

## What is still maintained

Most of the photo-restoration ecosystem is abandonware. Last PyPI release:

| Package | Version | Last release | State |
| --- | --- | --- | --- |
| `spandrel` | 0.4.2 | Feb 2026 | **maintained** |
| `iopaint` | 1.6.0 | Mar 2025 | repo archived Aug 2025 |
| `simple-lama-inpainting` | 0.1.2 | Jul 2023 | abandoned |
| `realesrgan` | 0.3.0 | Sep 2022 | abandoned |
| `gfpgan` | 1.3.8 | Sep 2022 | abandoned |
| `basicsr` | 1.4.2 | Aug 2022 | abandoned |

`basicsr` underpins `gfpgan` and `realesrgan`, and it imports
`torchvision.transforms.functional_tensor`, which modern torchvision removed.
Installing those three directly against a current stack breaks on import.

## Recommendation: IOPaint, in its own virtualenv

Despite the archive, IOPaint 1.6.0 is the best fit, because it bundles LaMa with
a brush UI *and* a batch mode whose interface is exactly what this pipeline
already emits.

It cannot share this project's virtualenv. Its pins are hard and old —
`Pillow==9.5.0`, `diffusers==0.27.2`, `huggingface-hub==0.25.2`,
`gradio==4.21.0`, `peft==0.7.1` — against this project's Pillow 13 and
numpy 2.5. `Pillow==9.5.0` also predates Python 3.12, so IOPaint needs its own
**Python 3.10 or 3.11** interpreter.

```powershell
py -3.11 -m venv C:\tools\iopaint-venv
C:\tools\iopaint-venv\Scripts\python.exe -m pip install `
  torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu126
C:\tools\iopaint-venv\Scripts\python.exe -m pip install iopaint
```

Then from this project:

```powershell
.\.venv\Scripts\python.exe -m restorepictures stage
```

which writes `processed-output/staged/images/` and `.../masks/` with matching
filenames, and prints the batch command to run against them.

For the interactive pass, IOPaint's own web UI has a brush, so it can be used
instead of this project's `review` page when working one photo at a time. The
`review` page exists because it edits the mask *this pipeline* consumes, across
a batch, without leaving the project.

## Order to run

1. **LaMa** for the mould regions — `iopaint run --model=lama --device=cuda`.
2. **CodeFormer or RestoreFormer** on faces only, after inpainting has settled
   the surrounding tone.
3. **Real-ESRGAN** last, through IOPaint's plugin rather than the dead
   standalone package.

## If IOPaint will not install

**ComfyUI** is actively maintained, runs on Pascal with a cu126 torch, and has
LaMa and inpainting nodes. Heavier to set up, no batch CLI contract as clean as
IOPaint's, but it will still be getting fixes in a year.

**spandrel** is the maintained way to load ESRGAN, GFPGAN and similar
checkpoints without `basicsr`. It is a model loader, not an application, so it
means writing the inference loop here — reasonable if the dependency on an
archived project becomes a problem.

Both are fallbacks. Try IOPaint first; it is the shortest path to a result.

## Verified install

On `gpu-desktop`, 14 Dec 2026. Everything below was run, not assumed.

| | |
| --- | --- |
| Python | `C:\Users\shaurya\AppData\Local\Programs\Python\Python311\python.exe` (3.11.9) |
| Venv | `C:\tools\iopaint-venv` |
| torch | 2.9.1+cu126, CUDA 12.6 |
| IOPaint | 1.6.0 |
| LaMa weights | `C:\Users\shaurya\.cache\torch\hub\checkpoints\big-lama.pt`, 196 MB |

The Pascal acceptance test passed:

```
arch_list ['sm_50','sm_60','sm_61','sm_70','sm_75','sm_80','sm_86','sm_90']
sm_61 present: True
device NVIDIA GeForce GTX 1080 Ti, 10.51 of 11.81 GB free
```

Installing IOPaint downgraded Pillow 13.0.0 to 9.5.0 and numpy 2.4.6 to 1.26.4
inside its venv, exactly as its pins require. torch still works afterwards —
rechecked, CUDA matmul still runs. This is why it cannot share this project's
environment.

### What it actually does

A 512x512 synthetic test with a 200x200 masked square:

```
changed inside mask   38207 of 40000
changed outside mask      0 of 222144
```

Nothing outside the mask moved, which is the property that matters: painting a
mask cannot damage intact parts of a photograph.

### Timings

A 1148x1692 image (2 MP, the size of the real scans) with 41.4% masked:

| Device | Inference | Wall clock incl. model load |
| --- | --- | --- |
| `--device=cuda` | 1 s | 10.5 s |
| `--device=cpu` | 7 s | 15.5 s |

Model load dominates a single image, so batch several at once and the ~9 s load
is paid once.

### The command

```powershell
C:\tools\iopaint-venv\Scripts\iopaint.exe run --model=lama --device=cuda `
  --image=<staged>\images --mask=<staged>\masks --output=<staged>\inpainted
```

`restorepictures stage` produces that `images`/`masks` pair and prints this
command with real paths filled in.

For the web UI instead:

```powershell
C:\tools\iopaint-venv\Scripts\iopaint.exe start --model=lama --device=cuda --port=8080
```

### Gotcha when driving this over Tether

Jobs run through `cmd /d /s /c`, so `|`, `>` and `<` inside a command are eaten
by cmd as pipes and redirects before PowerShell ever sees them. Python one-liners
containing comparisons fail with confusing errors. Send the script as
`powershell -NoProfile -EncodedCommand <base64 UTF-16LE>` instead.

Also: a job's child processes are killed when the job exits, so launching a GUI
installer with `Start-Process` and returning kills it immediately. Use `-Wait`,
and prefer silent flags — the Python installer needs
`/quiet InstallAllUsers=0 PrependPath=1`, since winget's `--disable-interactivity`
does not suppress the installer's own window.
