# Working in batches

```powershell
.\.venv\Scripts\python.exe -m restorepictures ui
```

Opens on `127.0.0.1:8765`. Scan everything first, then drop the whole lot in.

## The queue never closes

One worker runs at a time, because the GPU is the bottleneck and a serial queue
is easier to follow than a parallel one. Everything else is additive: uploads,
crops, marks and submissions all work while something is being restored, and
anything submitted joins the back of the line.

That is the point of the design. Scan a sheet, drop it in, crop it while the
previous one is on the GPU, submit, carry on.

## Two photographs on one sheet

A scanned sheet and a photograph are not the same thing, so the queue keys work
on **items**, not filenames. One scan can back several items, each with its own
crop, masks and output file.

1. Drop the sheet in once.
2. **Crop & mark**, drag a box round the first photograph, mark it, save.
3. On the card press **Second photo**. A new item appears, named `scan-b`,
   pointing at the same file.
4. Crop that one to the other photograph and save.

Both restore independently and land as separate files. Press **Second photo**
again for a third.

## Cropping replaced border trimming

The scanner already drops the empty bed, so whatever white is left is part of
the picture. Automatic trimming was removed: on a stained print the paper margin
is not separable from sunlit content by brightness, chroma or variance, and an
early version cut 300 rows of clean floor off a photograph.

Cropping is now a decision made in the UI, stored in `masks/<item>_crop.json`,
and applied at ingest. Changing a crop clears that item's marks, because they
were painted against the old frame.

## What the states mean

| Badge | Meaning |
| --- | --- |
| **ready** | uploaded, nothing done to it yet |
| **queued** | waiting for the worker |
| **running** | on the GPU now, with the current stage shown |
| **restored** | finished, downloadable |
| **failed** | the reason is printed on the card |

A failure never stops the queue; the worker catches it, records the reason and
moves on. **Clear finished** empties the completed rows without touching files.

If the inpainting server is unreachable the header says so, and scans still get
local repair — dust, scratches, fade and tone — but the mould is left alone
rather than silently skipped.

## Where things land

| Path | Contents |
| --- | --- |
| `raw-input/` | uploaded scans, untouched |
| `masks/` | crops, damage marks, keep marks, and the item index |
| `processed-output/` | working files |
| `processed-output/final/` | finished photographs |

Re-running an item overwrites its output. Crops and marks survive it.
