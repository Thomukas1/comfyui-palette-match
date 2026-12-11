"""Palette Color Match: correct a picture's colours toward a reference's, colour by colour.

Made for a character drawn again from another angle or in another pose, whose colours drift a little from its
reference (skin paler, cream turned white). It finds the main colours (the palette) of the character in each picture
by k-means in Lab, pairs each of the picture's colours with the nearest of the reference's, and moves every pixel by a
soft blend of its colours' shifts, so lines, shading and anti-aliased edges move smoothly with the flat colours.
`softness` is the width of that blend: wide enough (8) and a main colour borrows the shift of a nearby shading
colour, which may pair with a darker one; 4 kept every main colour within 1 delta E of the reference's.

Whole-image colour transfers (Reinhard, MKL, histogram matching) compare averages over everything in the frame: a side
view has a different mix of hair, skin and background than the front, so they overshoot, and they tint the
background. Here the background is left out, and each colour is matched to its own counterpart.

The character is found, when no mask is given, as everything that isn't the background: the area the colour of the
picture's border and connected to it, so near-white inside the outlines (cream, highlights) stays part of the
character. That needs a plain backdrop; on a scene, give masks (1 on the character). A colour of the picture farther
than `max_distance` from every reference colour is left as it is: something the reference doesn't show isn't forced
into the wrong colour. There is no fallback: a picture with no character in it raises an error.
"""
import numpy as np
import torch
from scipy import ndimage

SAMPLES = 40000      # pixels of each character the palette is found from
BACKDROP = 10.0      # Lab distance from the border's colour within which a pixel is backdrop
EDGE = 2             # pixels the backdrop is grown by, so the anti-aliased rim around the character stays as it is
CHUNK = 500000       # pixels moved at once, to bound memory on large pictures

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


def match(picture, reference, picture_mask, reference_mask, colors, max_distance, softness, strength):
    """Picture (h, w, 3) in 0-1, corrected toward reference; returns it and the character mask used."""
    lab, ref_lab = to_lab(picture), to_lab(reference)
    keep, ref_keep = character(lab, picture_mask), character(ref_lab, reference_mask)
    if not keep.any() or not ref_keep.any():
        raise ValueError('Palette Color Match found no character in the '
                         + ('picture' if not keep.any() else 'reference')
                         + ': on a busy or uneven background, give a mask')
    own = palette(lab[keep], colors)
    ref = palette(ref_lab[ref_keep], colors)
    distance = np.linalg.norm(own[:, None] - ref[None], axis=-1)
    shift = (ref[distance.argmin(1)] - own) * strength
    shift[distance.min(1) > max_distance] = 0

    pixels = lab[keep]
    moved = np.empty_like(pixels)
    for start in range(0, len(pixels), CHUNK):
        part = pixels[start:start + CHUNK]
        d2 = (part ** 2).sum(1, keepdims=True) - 2 * part @ own.T + (own ** 2).sum(1)
        weight = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * softness ** 2))
        moved[start:start + CHUNK] = part + (weight / weight.sum(1, keepdims=True)) @ shift
    out = picture.copy()
    out[keep] = to_rgb(moved)
    return out, keep


class PaletteColorMatch:
    """Correct a picture's colours toward a reference's, colour by colour, leaving the background as it is."""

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
                'max_distance': ('FLOAT', {'default': 25.0, 'min': 0.0, 'max': 100.0, 'step': 0.5,
                                           'tooltip': 'a colour farther than this (Lab) from every reference colour '
                                                      'is left as it is'}),
                'softness': ('FLOAT', {'default': 4.0, 'min': 1.0, 'max': 40.0, 'step': 0.5,
                                       'tooltip': 'how smoothly pixels between two colours blend their shifts; '
                                                  'lower snaps harder'}),
                'strength': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 2.0, 'step': 0.05,
                                       'tooltip': '1 moves each colour onto the reference\'s; 0.5 halfway'}),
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
