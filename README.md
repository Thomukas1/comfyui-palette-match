# Palette Color Match

A ComfyUI node that corrects a picture's colours toward a reference's, colour
by colour: skin to skin, shirt to shirt, hair to hair, leaving the background
as it is.

It is made for a character drawn again from another angle or in another pose,
from its reference: a side or back view, a new pose, an edit. Image models
keep the colours close, but not exactly: the skin comes out a little paler,
cream turns white, a red goes darker. On a character sheet, that small drift
makes the views look like different characters.

![The reference, a side view drawn from it with drifted colours, and the side view corrected](examples/palette-match.png)

*Left: the reference. Middle: a side view drawn from it, its skin paler and
its cream stripes nearly white. Right: the side view corrected; every main
colour is now within 1 delta E of the reference's.*

## Why not a colour transfer

Whole-image colour transfers (Reinhard, MKL, histogram matching, as in the
usual Color Match nodes) match the averages of everything in the frame. A
side view holds a different mix than the front (more hair, less face, more
background), so the averages differ even when the colours are right: they
overshoot, saturate, and tint the white background.

This node leaves the background out and pairs each colour with its own
counterpart, so how much of each colour a view shows doesn't matter.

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
   picture with the right colours, the one the view was drawn from.
3. Use its `image` output in place of the decoded one.

On a plain backdrop, it finds the character by itself. On a scene, give
`image_mask` and `reference_mask`, 1 on the character (from a
background-removal node, for example).

## How it works

1. **Find the character** in both pictures: everything but the backdrop, the
   area the colour of the picture's border and connected to it. Near-white
   inside the outlines, such as cream or highlights, stays part of the
   character.
2. **Find each character's main colours** (`colors` of them) by k-means in
   Lab, a colour space where distance follows how different colours look.
3. **Pair each of the picture's colours** with the nearest of the reference's.
   A colour drifts less than the distance between two different colours, so
   the nearest is its counterpart.
4. **Move every pixel** by a blend of its nearest colours' shifts, so lines,
   shading and anti-aliased edges move smoothly with the flat colours.

## Inputs

| Input | Default | What it does |
|---|---|---|
| `image` | | The picture to correct. A batch is corrected picture by picture. |
| `reference` | | The picture with the right colours. A batch of references pairs with the batch of images; one reference serves them all. |
| `colors` | 12 | How many main colours each character is split into. More tells close colours apart, such as red-orange skin from a red shirt. |
| `max_distance` | 25 | A colour of the picture farther than this (in Lab) from every reference colour is left as it is: something the reference doesn't show isn't forced into the wrong colour. |
| `softness` | 4 | How smoothly pixels between two colours blend their shifts. Higher lets a main colour borrow the shift of a nearby shading colour; lower snaps harder. |
| `strength` | 1.0 | 1 moves each colour onto the reference's; 0.5 halfway. |
| `image_mask` | | Optional: 1 on the character in `image`. Without it, everything but a plain backdrop. |
| `reference_mask` | | Optional: 1 on the character in `reference`. Without it, everything but a plain backdrop. |

## Outputs

- `image`: the corrected picture. Outside the character, its pixels are the
  input's, unchanged.
- `mask`: where it corrected, the character, to check what it found.

## Limits

- **The same lighting.** It moves colours onto the reference's, so a view lit
  differently on purpose (night, a coloured light) is moved back to the
  reference's light. It suits character sheets and views, not mood lighting.
- **Colours the reference shows.** A colour the reference doesn't show (a
  backpack seen only from behind) is left as it is when it's far from every
  reference colour, but pulled toward one when it's close to it.
- **Small drift.** A colour that drifted closer to another of the character's
  colours than to its own pairs with the wrong one. Raising `colors` helps
  when two of them are close.
- **A plain backdrop, or masks.** Without masks, a busy background is taken
  for part of the character. A picture where no character is found raises an
  error, so the run stops instead of correcting the wrong part.

## Licence

MIT
