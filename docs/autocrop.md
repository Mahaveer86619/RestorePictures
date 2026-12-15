# Album auto-cropper

A scratch tool, deliberately separate from the restore pipeline. It reads a
folder of album scans, proposes a box around each photograph it finds, lets you
adjust them, and writes the straightened crops somewhere else. It never writes
to the scan folder.

```
python tools/autocrop.py --src "C:/Users/pmaha/Pictures/Scans/mona-chitta-wedding"
```

Opens on <http://127.0.0.1:8766>. Crops land straight in the restore project's
`raw-input/`, so an exported photograph is ready to restore without being copied
anywhere. `--out` moves them, `--port` moves the server.

The adjusted boxes are kept apart from the crops, in
`cropped-output/<album>/autocrop.json`, because raw-input has to hold
photographs and nothing else. They are saved on every drag; exporting is a
separate step you press, and it is safe to press again after more scanning,
since each scan's previous crops are replaced rather than duplicated.

The folder is re-read every few seconds, so you can keep scanning into it with
the tool open and new pages appear in the list on their own.

## Why the pipeline's own detector does not work here

`analysis/detect.py` looks for prints lying on an empty scanner bed: near-white,
neutral, filling the border. That is the wrong picture of this job twice over.
The lid cannot close over a bound album, so the background is whatever the room
is rather than a white bed; and the Epson has already cropped to the book, so
there is no border to find. On the wedding scans `looks_like_bed_scan` returns
false and the background mask covers 99.9% of the frame.

What actually separates a photograph from its surroundings on an album page is
**colour**. Measured on those scans, chroma sits below 5 across the page, the
mould and the open-lid background, and above 14 inside a photograph. So the
detector thresholds blurred Lab chroma at 14, opens to drop specks, then closes
hard — a photograph contains neutral patches, a white shirt or a grey sky, that
must not break it into pieces — and takes the minimum-area rectangle of each
surviving blob, grown 3%. Erring generous is deliberate: pulling a corner in is
easier than hunting for an edge that was cut off.

This keys on colour, so a black-and-white photograph mounted on a pale page will
be missed. Add a box by hand for those.

## Which way is up

Album photographs are mounted whichever way fits the page, so most come out
sideways. The tool crops the candidate, turns it to each of the four quarter
turns, and runs the face detector on each, keeping the turn with the highest
summed confidence.

The threshold matters more than the method. The pipeline's own `find_faces` runs
at 0.5 so that mould-covered faces still register, and at 0.5 the detector will
happily report a face lying on its side — on the first attempt that produced a
confident 180° for three scans in a row, all wrong. At 0.8 it either knows which
way is up or returns nothing, and nothing is the honest answer: the box is left
unturned for you to fix.

On the first five wedding scans this got three of five right on its own and
abstained on the rest.

## What it will not do

Two photographs mounted touching each other come back as one box, because there
is no neutral gutter between them for the close operation to leave open.
Shrinking the kernel does not separate them. Use **Add a box** and drag, which is
two drags and faster than any heuristic worth writing.

## Afterwards

The crops are ordinary PNGs. Nothing is wired into the restore pipeline: when
you want to restore them, upload them through the main UI or copy them into
`raw-input/`.
