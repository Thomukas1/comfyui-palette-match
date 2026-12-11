# Palette Color Match

A ComfyUI node that corrects a picture's colours toward a reference's: skin to
skin, shirt to shirt, hair to hair, leaving the background as it is.

It is made for a character drawn again from another angle or in another pose,
from its reference: a side or back view, a new pose, an edit. Image models
keep the colours close, but not exactly: the skin comes out a little paler,
cream turns white, a red goes darker. On a character sheet, that small drift
makes the views look like different characters.

![The reference, a side view drawn from it with drifted colours, and the side view corrected](examples/palette-match.png)

*Left: the reference. Middle: a side view drawn from it, its skin paler and
its cream stripes nearly white. Right: the side view corrected; skin, red and
cream are now within about 1 delta E of the reference's, less than the eye
tells apart.*

## Why not a colour transfer

Whole-image colour transfers (Reinhard, MKL, histogram matching, as in the
usual Color Match nodes) match the averages of everything in the frame. A
side view holds a different mix than the front (more hair, less face, more
background), so the averages differ even when the colours are right: they
overshoot, saturate, and tint the white background.

This node leaves the background out and works from colours it can pair with
their own counterpart, so how much of each colour a view shows doesn't matter.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Thomukas1/comfyui-palette-match.git
```

Restart ComfyUI. It needs nothing beyond what ComfyUI already has (numpy,
scipy and torch).

## Use

1. Add **Palette Color Match** (under *image/color*) after the VAE Decode.
2. `image` is the picture to correct, the decoded view; `reference` is the
   picture with the right colours, the one the view was drawn from. Both have
   the character on a plain backdrop, such as white.
3. Use its `image` output in place of the decoded one.

There is nothing to set. A batch of images is corrected picture by picture,
against one reference or a batch of them. It works at any size: its
distances are between colours, not pixels.

## How it works

1. **Find the character** in both pictures: everything but the backdrop, the
   area the colour of the picture's border and connected to it. Near-white
   inside the outlines, such as cream or highlights, stays part of the
   character.
2. **Find each character's main colours** by k-means in Lab, a colour space
   where distance follows how different colours look, then merge colours
   that are nearly the same (shades of one skin), so each picture gets about
   one per distinct colour, however many the character has.
3. **Pair the colours it is sure of:** a colour of the picture and one of the
   reference that are each other's nearest, and close.
4. **Fit one overall shift** to those pairs: lightness, saturation, hue and
   tint, the same for every colour ("everything a little paler and cooler").
   A pair that disagrees with the rest counts less, so one wrong pair is
   outvoted. Every colour of the character takes this shift.
5. **Move the sure pairs the rest of the way**, each exactly onto its
   reference colour; pixels near such a colour take its move too, fading with
   the distance, blended so lines, shading and anti-aliased edges move
   smoothly.

So a small detail it can't pair for sure (a belt buckle, the eyes, a badge)
is never sent to another colour: it takes the overall shift, which is close
for it. Detail lowers how much is corrected exactly, never what is correct.

Outside the character, the output's pixels are the input's, unchanged.

Its settings were tuned on two characters, one with a few large colours and
one with small details (a belt, a hat band, eyes), and are fixed in the code
(the constants at the top of `palette_match.py`, each explained there).

## Limits

- **The same lighting.** It moves colours onto the reference's, so a view lit
  differently on purpose (night, a coloured light) is moved back to the
  reference's light. It suits character sheets and views, not mood lighting.
- **Small details get the overall shift only.** A colour too small to pair for
  sure (thin eyes in a side view) takes the overall shift and keeps any drift
  of its own: a duller iris stays duller. That is the price of never sending
  it to the wrong colour.
- **Colours the reference shows.** A colour the reference doesn't show (a
  backpack seen only from behind) takes the overall shift.
- **A plain backdrop.** A busy background is taken for part of the
  character. A picture where no character is found raises an error, so the
  run stops instead of correcting the wrong part.

## Licence

MIT
