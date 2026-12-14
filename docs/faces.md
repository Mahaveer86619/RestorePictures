# Face restoration

Faces are kept out of the inpainting mask and handled separately, because the
two models do opposite things. LaMa **replaces** a masked area with something
plausible; a face model **reconstructs** from the features that are still there.
Mask a face and you lose the person.

## What is available

IOPaint 1.6.0 ships two face models as plugins, both already installed on
`gpu-desktop`:

| Plugin | Weights | Notes |
| --- | --- | --- |
| **GFPGAN** v1.4 | 332 MB | the default |
| RestoreFormer | 290 MB | available with `--face-plugin RestoreFormer` |

**CodeFormer is not one of them.** IOPaint's plugin set is RealESRGAN, GFPGAN,
RestoreFormer, plus segmentation and background removal. Running CodeFormer
would mean a separate install against a real `basicsr`, which breaks on modern
torchvision and needs patching. GFPGAN is doing the job well enough that this has
not been worth it yet.

## Why GFPGAN is the default

Both were run on the first real print, a face carrying heavy fungal damage.

GFPGAN rebuilt the hair as hair, left noticeably less mould crust on the
forehead and cheek, and produced more natural eyes and skin tone. RestoreFormer
recovered the facial structure but kept much of the crust and sharpened it,
which drew attention to the damage rather than away from it.

Before either ran, the face was an unreadable pink smear. After, the eyes, nose
and mouth are legible.

## The honest caveat

Both models invent. The hair GFPGAN reconstructed is plausible hair, not a
recovery of the hair that was in the emulsion, because that information is gone.
On a damaged family photograph that is usually what is wanted — but it is
generation, not restoration, and it is worth knowing which one you are looking
at.

Skip it entirely with `--no-face` if you would rather keep the real, damaged
face.
