# Roadmap

## Where the proof of concept landed

Geometry works. The first scan was located on the bed, deskewed and cropped
correctly with no tuning, and several prints per bed are handled by the same
code path.

Repair does not work yet, in the sense that matters. The proof-of-concept print
carries heavy fungal damage across most of its area, and the current steps leave
it essentially untouched. The first set of defaults made it actively worse:
CLAHE plus unsharp masking amplified the mould texture into harsh crust and
pushed the frame magenta. Those two steps are now opt-in, which stops the harm
but does not repair anything.

## Next: masked inpainting

The gap is that `remove_dust` only finds specks. Mould is a large, connected,
textured region, and it needs to be found and filled rather than smoothed.

Sketch:

1. Build a damage mask. Mould on a colour print reads as low-saturation,
   high-brightness, high-local-variance regions that do not match the
   surrounding colour distribution. A first pass can threshold in HSV and grow
   the result morphologically.
2. Let the mask be corrected by hand. Fully automatic detection will clip faces
   and highlights, so the mask should be writable to PNG, editable, and
   reloadable.
3. Inpaint. `cv2.INPAINT_TELEA` is already a dependency and is adequate for
   thin scratches, but it blurs across regions this large. `LaMa` or a
   comparable learned model is the realistic choice for substantial areas.

## Beyond that

- **Face restoration**: faces are where damage is most noticeable and where
  generative models help most. GFPGAN or CodeFormer, applied only inside
  detected face boxes so the rest of the frame stays authentic.
- **Colour recovery**: the current percentile stretch is global. Dye layers in
  colour prints fade at different rates, so per-layer modelling would beat a
  linear stretch.
- **Batch report**: an HTML contact sheet of every before/after pair, to judge a
  whole box of photographs in one pass rather than file by file.
- **Non-destructive record**: store the settings used per image so a restoration
  can be reproduced or revised later.

## Open question

How much reconstruction is wanted. Inpainting and generative face repair invent
detail that was never in the print. For family photographs that may be exactly
right, or it may not be — worth deciding deliberately before building it.
