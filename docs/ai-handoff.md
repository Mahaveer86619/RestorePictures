# Handing off to a learned model

This pipeline stops where classical methods stop being honest. Everything up to
that line is preparation for a model that can invent plausible content.

## What `process` hands over

For each photo it writes three files into `processed/`:

| File | Purpose |
| --- | --- |
| `<stem>.png` | the image, deskewed, fine damage repaired, tone corrected |
| `<stem>_mask.png` | white where mould must be replaced, black elsewhere |
| `<stem>_overlay.jpg` | review image — red is region damage, yellow is fine |

That pair of image and mask is exactly the input contract for LaMa and most
other inpainting models: same dimensions, white means fill.

## Order of operations

Run the learned stages in this order, because each one assumes the previous
has already happened.

1. **Inpaint the regions.** LaMa, or an equivalent. It fills the mould zones
   with plausible background. Feed it `<stem>.png` and `<stem>_mask.png`.
2. **Restore the face.** CodeFormer or GFPGAN, restricted to detected face
   boxes. Running it before inpainting wastes effort, because inpainting can
   alter the surrounding tone the face model blends into.
3. **Upscale last.** Real-ESRGAN or similar. Upscaling earlier magnifies damage
   and makes the mask coarser than the detail it has to follow.

## Fix the mask by hand first

Automatic detection is a first pass, not an answer. It finds mould by
brightness, greyness and micro-texture, so it misses broad tonal staining that
has no texture, and it occasionally flags a sharply lit edge.

Open `<stem>_mask.png` in any editor, paint white over what was missed, black
over what was wrongly caught, save it, then re-run pointing at it:

```powershell
.\.venv\Scripts\python.exe -m restorepictures process --masks processed
```

A hand-corrected mask is worth more to the inpainting result than any amount of
threshold tuning here, and `process` reports `used hand-edited mask` when it
picks one up.

## What not to expect

Inpainting does not recover the photograph. It replaces destroyed areas with
something that looks reasonable, and on this set roughly a fifth to two fifths
of each frame falls in that category. The subject, the chair and the sunlit
ground survive and are genuinely restorable. The foliage behind them does not
survive, and whatever appears there afterwards will be invention.

Worth deciding deliberately whether that is wanted for family photographs
before running step 1.
