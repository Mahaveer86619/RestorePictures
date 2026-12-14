# Damage detection

Two kinds of damage need two different repairs, so `damage.build_mask` returns
two masks rather than one.

**Fine damage** is specks, scratches and dye spots. It is small, scattered and
surrounded by intact emulsion, so classical inpainting has enough context to
fill it convincingly. The pipeline repairs this itself.

**Region damage** is mould. It is contiguous, covers a large fraction of the
frame, and the emulsion underneath is gone rather than obscured. Classical
inpainting over an area that size smears rather than reconstructs, so this mask
is written out for a learned model instead of being filled here.

## How mould is recognised

Three cues have to agree, and the third one is what makes it work.

1. **Lightness lift.** Mould grew on top of the emulsion, so it reads brighter
   than a median-filtered copy of its surroundings.
2. **Low chroma.** It is grey or white where the photograph was coloured.
3. **Micro-texture.** It is chaotic at pixel scale.

The first two alone were tried and failed badly: pale clothing and sunlit
concrete are also bright and desaturated, and the mask swallowed the subject's
shirt and most of the ground. Local standard deviation at roughly one percent of
the frame, split by Otsu, separates them — mould is textured, fabric and
concrete are smooth.

Dye staining gets the same treatment. On its own, "unusually magenta" flags a
red plastic chair and sunlit skin, so staining only counts where it sits near
detected crust.

## Known failure modes

**Broad tonal staining is missed.** Where mould has discoloured the print
without leaving texture, no cue fires. The detector reports around 20% of a
frame that reads as closer to 40% damaged by eye. The reported figure is a
floor, not an estimate.

**Sharp lit edges are occasionally caught.** Chair legs and the edge of a foot
pick up fine-mask pixels. Harmless at fine-mask scale — the inpainting radius is
small and the surrounding context is good — but visible in the overlay.

**Thresholds are tuned on one photograph.** Both scans so far are the same
print. Expect to retune `crust_lift` and `crust_chroma` on a different box of
photographs.

Because of all three, the mask is designed to be overwritten by hand. See
[ai-handoff.md](ai-handoff.md).

## Detecting the scan type

`detect.looks_like_bed_scan` decides whether photo-splitting should run at all,
by measuring how much of the outer frame is near-white neutral.

An A4 bed scan with one print on it reads near 100%. A scan already cropped to
the print reads near 28%, because its border is stained paper rather than empty
bed. Below 60%, splitting is skipped entirely.

This matters because the bed mask was originally Otsu-thresholded, which split
on whatever was darkest and discarded sunlit ground running to the print edge —
it cut a third off the bottom of a photograph, the intact third. The bed is now
identified explicitly as near-white and neutral, which recovers 99% of a skewed
print laid on a synthetic bed, versus 75% under Otsu.
