# Scanning for restoration

The scanner is an Epson L385 on Wi-Fi at `192.168.29.19`, driven from Epson
Scan 2. Windows' own Scan app only reaches the printer over USB, so it cannot
be used here.

## What the proof-of-concept scan showed

The first scan, `img20261214_19170907.pdf`, was captured at default settings:

| | |
| --- | --- |
| Format | PDF wrapping a lossy JPEG |
| Bed capture | 2481 x 3506 px — the full A4 bed at 300 dpi |
| File size | 305 KB for 8.7 MP |
| Print area | 1320 x 1161 px, about 17.6% of the bed |

Three problems follow from that.

The whole bed was scanned for a print occupying a sixth of it, so the print
itself only carries 1.5 MP. At 300 dpi a roughly 4.4 x 3.9 inch print cannot
give more, but scanning the print area at 600 dpi would have yielded four times
the pixels for the same effort.

305 KB for an 8.7 MP frame is heavy JPEG compression. The artefacts it
introduces sit in the same frequency range as film grain and fine damage, which
makes later repair harder to do cleanly.

PDF adds nothing for a photograph. It is a container that has to be unwrapped
before any pixel work can start.

## Settings to use instead

- **Format**: TIFF, or PNG. Lossless, so repeated processing does not degrade.
- **Resolution**: 600 dpi for prints up to 5 x 7 inches, 300 dpi for larger.
  Higher than 600 dpi on a consumer flatbed mostly resolves paper texture.
- **Image Type**: 24-bit Colour, even for black and white prints — the colour
  channels carry stain and toning information useful during repair.
- **Marquee**: drag a selection around the print rather than scanning the whole
  bed. Several prints can share one pass; `detect` separates them.
- Leave Epson's own Unsharp Mask, Descreening and Dust Removal **off**. They
  bake decisions into the capture that cannot be undone, and this pipeline does
  the same work reversibly.

## Handling damaged prints

Prints with mould or fungus should be scanned before any cleaning attempt, and
handled by the edges. The scan is the only thing that will not degrade further.
