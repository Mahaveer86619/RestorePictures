# The restore flow

One scan in, one finished photograph out:

```powershell
.\.venv\Scripts\python.exe -m restorepictures restore
```

Everything between is automatic, including the GPU stage. Measured end to end on
two 2-megapixel scans: **70 seconds**.

## Stages

```
raw-input/*.png
   |
   ingest          PDF or image in, BGR array out
   detect          crop prints off the bed, if this is a bed scan
   damage          fine mask + region mask
   subject         find faces, build the protect mask
   -- protect subtracted from both damage masks --
   repair          dust, scratches, fade, tone
   remote.inpaint  LaMa on the GPU, over the tailnet
   remote.plugin   GFPGAN on the faces
   border          trim the paper margin (opt-in)
   |
processed-output/final/*.png
```

Working files land in `processed-output/`, the finished image in
`processed-output/final/`.

## Protection is the important part

LaMa **replaces** what it is given; it does not restore it. A masked face comes
back as a plausible stranger. So the damage mask has the protect mask subtracted
from it before anything is sent to the GPU, and faces go to a face model
afterwards instead, which works from the real features underneath.

The protect mask is the union of:

- **detected faces**, via OpenCV's YuNet, padded by 45% of the box
- **anything painted green** in `review`, stored as `masks/<stem>_protect.png`

YuNet's usual 0.9 confidence floor finds nothing on a mould-covered face, so
`subject.py` runs at 0.5. On the first real print it found the face at
`x=490 y=488 w=108 h=126` with confidence 0.77, through the damage.

Face protection alone covered about 2.5% of that frame. If the damage mask is
reaching into clothing or a chair, paint the rest green in `review`.

## The GPU stage

`remote.py` talks to an IOPaint server over HTTP:

- `POST /api/v1/inpaint` — LaMa fills the region mask
- `POST /api/v1/run_plugin_gen_image` — GFPGAN or RestoreFormer over the frame

Start the server on the GPU machine (see [local-models.md](local-models.md)):

```powershell
iopaint start --model=lama --device=cuda --host=0.0.0.0 --port=8080 `
  --enable-gfpgan --gfpgan-device=cuda `
  --enable-restoreformer --restoreformer-device=cuda `
  --enable-realesrgan --realesrgan-device=cuda
```

If the server is unreachable, `restore` says so, leaves the mould in place,
finishes the local stages anyway and exits non-zero. It never silently produces
a half-restored file that looks finished.

Skip the GPU entirely with `--no-gpu`, or keep inpainting but leave faces with
`--no-face`.

## Border trimming is off by default

See [border.md](border.md). Short version: on a stained print the paper margin
cannot be told apart from sunlit content, and the naive version cut 300 pixels
of floor off a photograph. Enable deliberately with `--trim`.
