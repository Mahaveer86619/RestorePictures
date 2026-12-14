# Pipeline

A scan moves through four modules. Each one is independent, so a stage can be
skipped from the CLI without disturbing the others.

```
raw/*.pdf|*.jpg
      |
   ingest    decode pages to BGR arrays
      |
   detect    find prints on the bed, deskew, crop
      |
   restore   dust, fade, optional contrast/sharpen/denoise
      |
  pipeline   orchestrate and write
      |
processed/*.png
```

## ingest

Epson Scan 2 writes PDF by default, so a PDF is treated as a container rather
than a document. `pikepdf.PdfImage` pulls the embedded image out without
re-encoding it, which matters because the embedded stream is already lossy JPEG
and a second compression pass would compound the damage.

Everything becomes an OpenCV BGR array, so the rest of the code never branches
on input format.

## detect

The empty bed scans as near-white with the lid shut, so Otsu thresholding on a
blurred greyscale separates print from background cleanly. Contours below one
percent of page area are discarded as dust and scanner edge artefacts.

Each surviving contour becomes a `minAreaRect`, which is rectified with a
perspective transform rather than a plain rotation. That corrects a print lying
slightly skewed on the glass in one step.

A small inset is trimmed after cropping. Otsu tends to include a hairline of
white bed around the print, and that fringe would otherwise skew the percentile
stretch in the next stage.

Because detection returns a list, several prints laid on the bed at once are
separated into individual files automatically.

## restore

Deliberately conservative. The ordering matters: physical defects are removed
before anything touches the tone curve, so dust is not first stretched and then
inpainted around.

- **remove_dust** — flags pixels deviating more than four standard deviations
  from a median-filtered copy, then inpaints them. This catches specks, not
  large damage.
- **correct_fade** — stretches each channel between its 0.5 and 99.5 percentile.
  Fading and colour casts are the same defect seen per channel, so one operation
  fixes both. Wider percentiles are gentler; narrowing them clips more.
- **local_contrast** — CLAHE on the L channel. Off by default.
- **sharpen** — unsharp mask. Off by default.
- **denoise** — non-local means. Slow, and softens detail on prints that are not
  actually grainy.

`local_contrast` and `sharpen` are opt-in because of what the first real scan
showed: on a print with fungal damage, both amplified the damage texture far
more than they recovered detail, and the result was clearly worse than the
untouched crop. They remain available for clean prints, where they help.

## pipeline

Applies the enabled steps and writes the result. Output is PNG by default, since
these are archival masters; JPEG is available for sharing.

`cv2.imwrite` cannot handle non-ASCII paths on Windows, so frames are encoded to
a buffer and written with `Path.write_bytes`.
