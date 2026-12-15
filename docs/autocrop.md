# Album auto-cropper

A scratch tool, deliberately separate from the restore pipeline. It reads a
folder of album scans, proposes a box around each photograph it finds, lets you
adjust them, and writes the straightened crops somewhere else. It never writes
to the scan folder.

```
python tools/autocrop.py --root "C:/Users/pmaha/Pictures/Scans"
```

Opens on <http://127.0.0.1:8766>. Crops land straight in the restore project's
`raw-input/`, so an exported photograph is ready to restore without being copied
anywhere. `--out` moves them, `--port` moves the server.

The adjusted boxes are kept apart from the crops, in
`cropped-output/<album>/autocrop.json`, because raw-input has to hold
photographs and nothing else. They are saved on every drag; exporting is a
separate step you press, and it is safe to press again after more scanning,
since each scan's previous crops are replaced rather than duplicated.

Every subfolder under the root is an album, listed with its own heading and its
own album type. `--ignore` takes a comma-separated list of folder names to leave
alone and defaults to `ignore`, which is the place to put scans you have
finished with or never want.

Both the folders and their contents are re-read every few seconds, so a new
album folder and new pages inside one both appear on their own while you keep
scanning.

Albums are keyed by folder name. Renaming an album folder therefore looks like a
new, empty album: move `cropped-output/<old name>` to `cropped-output/<new name>`
to carry the adjusted boxes across.

## Album type

The tool has two detectors, because two albums in this collection needed
genuinely different approaches, and picking the wrong one wastes your time
rather than merely losing accuracy. The choice is in the header and is
remembered per album.

### photos mounted on a page

For small, vivid prints stuck onto a page with space around them. **Colour**
separates them: measured on the wedding album, chroma sits below 5 across the
page, the mould and the open-lid background, and above 14 inside a photograph.
So it thresholds blurred Lab chroma at 14, opens to drop specks, then closes
hard — a photograph contains neutral patches, a white shirt or a grey sky, that
must not break it into pieces — and takes the minimum-area rectangle of each
blob, grown 3%.

### one photo per page

For albums where a single print fills each page. The puri album is this shape,
and it is also **faded**: chroma there peaks around 7 to 11, so the threshold
above finds a bright sari and misses the photograph around it.

What is reliable in that case is the structure rather than the content. The
backdrop is sampled from the edges of the scan — the lid cannot close over a
bound book, so it is whatever the room is, not white — and everything far from
that colour in Lab is the album. The fold is the row across the album carrying
the least detail, and each side of it becomes a page, inset slightly.

This proposes one box per page whether or not a photograph is mounted there, so
a blank page gets a box you delete.

## Why the pipeline's own detector works for neither

`analysis/detect.py` looks for prints lying on an empty scanner bed: near-white,
neutral, filling the border. That is the wrong picture of this job twice over.
The lid cannot close over a bound album, so the background is the room rather
than a white bed; and the Epson has already cropped to the book, so there is no
border to find. On the wedding scans `looks_like_bed_scan` returns false and the
background mask covers 99.9% of the frame.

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
Shrinking the kernel does not separate them, and four kernel sizes were tried.
Press **Split**, which cuts the selected box in half the long way, then drag the
edges to fit.

Both detectors propose; neither decides. A black-and-white print on a pale page
will be missed by the colour detector, and a page-filling detector will happily
box a blank page. Adjusting is the point.

## Afterwards

The crops are ordinary PNGs. Nothing is wired into the restore pipeline: when
you want to restore them, upload them through the main UI or copy them into
`raw-input/`.
