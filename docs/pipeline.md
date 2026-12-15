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
  Stretches lightness between its 0.5 and 99.5 percentile for the fade, then
  shifts the two Lab colour axes toward neutral for the cast, measuring only the
  pixels outside the damage mask. See "tone on a damaged print" below.
- **local_contrast** — CLAHE on the L channel. Off by default.
- **sharpen** — unsharp mask. Off by default.
- **denoise** — non-local means. Slow, and softens detail on prints that are not
  actually grainy.

### Tone on a damaged print

The obvious way to undo fading is to stretch each RGB channel to its own full
range, which is what a scanner's "auto colour" does. On these prints it was
measurably wrong three times over, and it was the source of the pink cast on
every result:

- The stains sit at both ends of every channel's histogram, so the damage, not
  the photograph, decided the limits.
- Forcing all three channels into one range does not merely remove a cast, it
  swings past neutral into the opposite one. Across the seven test scans the
  blue cast of −14 (mean |R−B|) came out at +7.5 — pink, and no closer to
  neutral than it started.
- The per-channel gains pull colours apart, which makes magenta mould louder
  than the picture it is sitting on.

Brightness and colour are now handled apart, in Lab: lightness is stretched for
the fade, and the colour axes are shifted toward neutral by a fraction of their
median offset, which cannot overshoot and leaves saturation alone. Both
measurements skip the damaged pixels. On the same seven scans that takes the
residual cast to 4.3 with saturation and sharpness unchanged.

`local_contrast` and `sharpen` are opt-in because of what the first real scan
showed: on a print with fungal damage, both amplified the damage texture far
more than they recovered detail, and the result was clearly worse than the
untouched crop. They remain available for clean prints, where they help.

## pipeline

Applies the enabled steps and writes the result. Output is PNG by default, since
these are archival masters; JPEG is available for sharing.

`cv2.imwrite` cannot handle non-ASCII paths on Windows, so frames are encoded to
a buffer and written with `Path.write_bytes`.
