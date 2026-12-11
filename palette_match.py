"""Palette Color Match: correct a picture's colours toward a reference's, leaving the background as it is.

Made for a character drawn again from another angle or in another pose, whose colours drift a little from its
reference (skin paler, cream turned white). It finds the main colours (the palette) of the character in each picture
by k-means in Lab and pairs those it is sure of: two colours, one in each picture, that are each other's nearest and
closer than `max_distance`. From the sure pairs it fits one overall shift (lightness gain and offset; saturation, hue
and a tint, the same for every colour), applied to every colour; then each sure pair is moved the rest of the way onto
the reference's colour. Every pixel takes a soft blend of its colours' remaining moves (`softness`), so lines, shading
and anti-aliased edges move smoothly with the flat colours.

Traps:
- Pairing every colour with its nearest in the reference breaks on detailed characters: k-means gives its clusters to
  the large areas, so a small distinct colour (a yellow belt, about 1% of the character) can get none in the
  reference, by chance of the seeding, and the picture's yellow is pulled to the nearest one there is (the khaki
  coat). A colour without a sure pair only takes the overall shift, which is close for it and never another colour.
- The overall shift has few parameters on purpose. A full affine map in Lab, fit to a dozen pairs, bends the colours
  between them (a grey-blue turned blue); this one moves all colours alike. It is pulled toward no change (RIDGE) and
  a pair that disagrees with the rest counts less (HUBER), so one wrong pair is outvoted. Being each other's nearest
  doesn't make two colours the same (a grey-blue and a cream, 18 apart, when the picture's palette has no cream of its
  own): after the overall shift true partners are within about 5, so a pair farther apart than LEFTOVER then isn't
  moved the rest of the way.
- Nearest isn't close, for pixels either: a colour too small to get a palette colour of its own (a grey-blue
  highlight, under half a percent) would take the whole remaining move of the nearest palette colour, a lighter grey,
  however far it is. The remaining move fades with the distance to the nearest palette colour (REACH), so such pixels
  take only the overall shift.
- `softness` wide enough (8) lets a main colour borrow the remaining move of a nearby shading colour, which may pair
  with a darker one; 4 kept the main colours within 1 delta E of the reference's.

Whole-image colour transfers (Reinhard, MKL, histogram matching) compare averages over everything in the frame: a side
view has a different mix of hair, skin and background than the front, so they overshoot, and they tint the
background. The character is found, when no mask is given, as everything but the backdrop: the area the colour of the
picture's border and connected to it, so near-white inside the outlines (cream, highlights) stays part of the
character. That needs a plain backdrop; on a scene, give masks (1 on the character). There is no fallback: a picture
with no character in it raises an error.
"""
import numpy as np
import torch
from scipy import ndimage

SAMPLES = 40000      # pixels of each character the palette is found from
BACKDROP = 10.0      # Lab distance from the border's colour within which a pixel is backdrop
EDGE = 2             # pixels the backdrop is grown by, so the anti-aliased rim around the character stays as it is
CHUNK = 500000       # pixels moved at once, to bound memory on large pictures
HUBER = 3.0          # Lab: a sure pair the overall shift misses by more than this counts less in its fit
RIDGE = 0.02         # pull of the overall shift toward no change, as a share of the pairs' weight
LEFTOVER = 8.0       # Lab: a sure pair still this far apart after the overall shift only takes the overall shift
REACH = 8.0          # Lab: how far from a palette colour a pixel still takes its move the rest of the way

_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_TO_RGB = np.linalg.inv(_TO_XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def to_lab(rgb):
    """sRGB in 0-1 to CIE Lab (D65)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _TO_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def to_rgb(lab):
    """CIE Lab (D65) to sRGB in 0-1, clipped."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 0.2069, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    linear = np.clip(xyz @ _TO_RGB.T, 0, None)
    return np.clip(np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055), 0, 1)


def character(lab, mask=None):
    """Where the character is: the mask if given, else everything but the backdrop connected to the border."""
    if mask is not None:
        return mask > 0.5
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    backdrop = np.linalg.norm(lab - np.median(border, 0), axis=-1) < BACKDROP
    regions, _ = ndimage.label(backdrop)
    edge = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    backdrop = np.isin(regions, edge[edge > 0])
    return ~ndimage.binary_dilation(backdrop, iterations=EDGE)


def palette(pixels, k, seed=0):
    """The k main colours of pixels (n, 3) by k-means, seeded k-means++ so the same pictures give the same palette."""
    rng = np.random.default_rng(seed)
    if len(pixels) > SAMPLES:
        pixels = pixels[rng.choice(len(pixels), SAMPLES, replace=False)]
    k = min(k, len(pixels))
    centers = [pixels[rng.integers(len(pixels))]]
    nearest = ((pixels - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        total = nearest.sum()
        pick = rng.choice(len(pixels), p=nearest / total) if total > 0 else rng.integers(len(pixels))
        centers.append(pixels[pick])
        nearest = np.minimum(nearest, ((pixels - centers[-1]) ** 2).sum(1))
    centers = np.array(centers)
    for _ in range(30):
        labels = ((pixels[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        moved = np.array([pixels[labels == i].mean(0) if (labels == i).any() else centers[i] for i in range(k)])
        if np.allclose(moved, centers, atol=0.01):
            break
        centers = moved
    return centers


def shift(lab, params):
    """The overall shift of Lab colours (n, 3): lightness gain and offset; a and b scaled and turned together
    (saturation, hue), then offset (tint)."""
    gain, offset, p, q, tint_a, tint_b = params
    return np.stack([gain * lab[:, 0] + offset,
                     p * lab[:, 1] - q * lab[:, 2] + tint_a,
                     q * lab[:, 1] + p * lab[:, 2] + tint_b], 1)


def fit_shift(own, ref, weight):
    """Fit the overall shift to the sure pairs own -> ref, weighted, robust, pulled toward no change."""
    count = len(own)
    lightness = np.stack([own[:, 0], np.ones(count)], 1)
    colour = np.vstack([np.stack([own[:, 1], -own[:, 2], np.ones(count), np.zeros(count)], 1),
                        np.stack([own[:, 2], own[:, 1], np.zeros(count), np.ones(count)], 1)])
    target = np.concatenate([ref[:, 1], ref[:, 2]])
    # the gains are pulled harder than the offsets: a gain of 1.01 moves a colour as far as an offset of about 1
    pull_l, pull_c = np.diag([100.0, 1.0]), np.diag([100.0, 100.0, 1.0, 1.0])
    robust = np.ones(count)
    for _ in range(20):
        w = weight * robust
        ridge = RIDGE * w.sum()
        gain, offset = np.linalg.solve(lightness.T @ (lightness * w[:, None]) + ridge * pull_l,
                                       lightness.T @ (ref[:, 0] * w) + ridge * pull_l @ [1.0, 0.0])
        wc = np.concatenate([w, w])
        p, q, tint_a, tint_b = np.linalg.solve(colour.T @ (colour * wc[:, None]) + ridge * pull_c,
                                               colour.T @ (target * wc) + ridge * pull_c @ [1.0, 0.0, 0.0, 0.0])
        params = (gain, offset, p, q, tint_a, tint_b)
        miss = np.linalg.norm(shift(own, params) - ref, axis=1)
        robust = np.where(miss <= HUBER, 1.0, HUBER / np.maximum(miss, 1e-9))
    return params


def match(picture, reference, picture_mask, reference_mask, colors, max_distance, softness, strength):
    """Picture (h, w, 3) in 0-1, corrected toward reference; returns it and the character mask used."""
    lab, ref_lab = to_lab(picture), to_lab(reference)
    keep, ref_keep = character(lab, picture_mask), character(ref_lab, reference_mask)
    if not keep.any() or not ref_keep.any():
        raise ValueError('Palette Color Match found no character in the '
                         + ('picture' if not keep.any() else 'reference')
                         + ': on a busy or uneven background, give a mask')
    pixels, ref_pixels = lab[keep], ref_lab[ref_keep]
    own, ref = palette(pixels, colors), palette(ref_pixels, colors)

    distance = np.linalg.norm(own[:, None] - ref[None], axis=-1)
    nearest = distance.argmin(1)
    sure = np.array([i for i in range(len(own))
                     if distance[:, nearest[i]].argmin() == i and distance[i, nearest[i]] < max_distance], dtype=int)
    if len(sure):
        def share(px, centers):
            labels = ((px[::20, None] - centers[None]) ** 2).sum(-1).argmin(1)
            return np.bincount(labels, minlength=len(centers)) / len(labels)
        area = np.minimum(share(pixels, own)[sure], share(ref_pixels, ref)[nearest[sure]])
        params = fit_shift(own[sure], ref[nearest[sure]], np.sqrt(area))
    else:
        params = (1.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    rest = np.zeros_like(own)                            # what's left after the overall shift, for the sure pairs
    rest[sure] = ref[nearest[sure]] - shift(own[sure], params)
    rest[np.linalg.norm(rest, axis=1) > LEFTOVER] = 0    # still far apart after it: not the same colour after all

    moved = np.empty_like(pixels)
    for start in range(0, len(pixels), CHUNK):
        part = pixels[start:start + CHUNK]
        d2 = (part ** 2).sum(1, keepdims=True) - 2 * part @ own.T + (own ** 2).sum(1)
        closest = d2.min(1, keepdims=True)
        weight = np.exp(-(d2 - closest) / (2 * softness ** 2))
        reach = np.exp(-np.maximum(closest, 0) / (2 * REACH ** 2))   # far from every palette colour: shift only
        target = shift(part, params) + reach * (weight / weight.sum(1, keepdims=True)) @ rest
        moved[start:start + CHUNK] = part + (target - part) * strength
    out = picture.copy()
    out[keep] = to_rgb(moved)
    return out, keep


class PaletteColorMatch:
    """Correct a picture's colours toward a reference's, leaving the background as it is."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'image': ('IMAGE', {'tooltip': 'the picture to correct, such as a new view of the character'}),
                'reference': ('IMAGE', {'tooltip': 'the picture with the right colours, such as the character\'s '
                                                   'front'}),
                'colors': ('INT', {'default': 12, 'min': 2, 'max': 32,
                                   'tooltip': 'how many main colours each character is split into; more tells '
                                              'close colours apart (skin from a red shirt)'}),
                'max_distance': ('FLOAT', {'default': 20.0, 'min': 0.0, 'max': 100.0, 'step': 0.5,
                                           'tooltip': 'two colours farther apart than this (Lab) are never taken '
                                                      'for the same colour'}),
                'softness': ('FLOAT', {'default': 4.0, 'min': 1.0, 'max': 40.0, 'step': 0.5,
                                       'tooltip': 'how smoothly pixels between two colours blend their moves; '
                                                  'lower snaps harder'}),
                'strength': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 2.0, 'step': 0.05,
                                       'tooltip': '1 moves the colours onto the reference\'s; 0.5 halfway'}),
            },
            'optional': {
                'image_mask': ('MASK', {'tooltip': '1 on the character in image; without it, everything but a '
                                                   'plain backdrop'}),
                'reference_mask': ('MASK', {'tooltip': '1 on the character in reference; without it, everything '
                                                       'but a plain backdrop'}),
            },
        }

    RETURN_TYPES = ('IMAGE', 'MASK')
    RETURN_NAMES = ('image', 'mask')
    OUTPUT_TOOLTIPS = ('the corrected picture', 'where it was corrected: the character')
    FUNCTION = 'run'
    CATEGORY = 'image/color'

    def run(self, image, reference, colors, max_distance, softness, strength, image_mask=None, reference_mask=None):
        def plane(masks, i):
            return None if masks is None else masks[min(i, masks.shape[0] - 1)].cpu().numpy()

        pictures, masks = [], []
        for i in range(image.shape[0]):
            picture = image[i, :, :, :3].cpu().numpy().astype(np.float64)
            ref = reference[min(i, reference.shape[0] - 1), :, :, :3].cpu().numpy().astype(np.float64)
            out, keep = match(picture, ref, plane(image_mask, i), plane(reference_mask, i),
                              colors, max_distance, softness, strength)
            result = image[i].clone()
            result[:, :, :3] = torch.from_numpy(out).to(image)
            pictures.append(result)
            masks.append(torch.from_numpy(keep.astype(np.float32)))
        return torch.stack(pictures), torch.stack(masks)


NODE_CLASS_MAPPINGS = {'PaletteColorMatch': PaletteColorMatch}
NODE_DISPLAY_NAME_MAPPINGS = {'PaletteColorMatch': 'Palette Color Match'}
