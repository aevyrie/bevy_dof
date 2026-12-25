"""Compares renders from the `dof_eval` example with a ground truth.

    python3 report/compare.py out/truth.hdr16 out/new.hdr16 out/old.hdr16 [--png out/compare.png]
        [--crop X,Y,W,H] [--zoom N] [--aces]

Prints each image's error against the first: the root mean square difference of the tonemapped
images, on a scale of 0 to 255, over the whole image and over the worst tenth of its 16x16 blocks,
and the image's total light as a share of the truth's. `--png` saves them side by side,
with `--aces` tonemapped by ACES instead, which leaves the errors as they are.
"""
import argparse
import numpy as np
from PIL import Image


def load(path):
    data = open(path, "rb").read()
    width, height = np.frombuffer(data[:8], "<u4")
    return np.frombuffer(data[8:], "<f2").reshape(height, width, 4)[..., :3].astype(np.float32)


def shown(image, exposure=1.0):
    """Reinhard by luminance, then sRGB's gamma, approximately."""
    image = np.maximum(image, 0) * exposure
    luminance = image @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return 255 * np.clip(image / (1 + luminance[..., None]), 0, 1) ** (1 / 2.2)


def aces(image, exposure=1.0):
    """Bevy's `Tonemapping::AcesFitted`, then sRGB's transfer function."""
    to_rrt = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
    to_rgb = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])
    v = np.maximum(image, 0) * exposure @ to_rrt.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    v = np.clip(v @ to_rgb.T, 0, 1)
    return 255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def error(a, b):
    squared = ((a - b) ** 2).mean(-1)
    h, w = (n // 16 * 16 for n in squared.shape)
    blocks = squared[:h, :w].reshape(h // 16, 16, w // 16, 16).mean((1, 3)).ravel()
    worst = np.sort(blocks)[-len(blocks) // 10:]
    return squared.mean() ** 0.5, worst.mean() ** 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("truth")
    parser.add_argument("images", nargs="*")
    parser.add_argument("--png")
    parser.add_argument("--crop")
    parser.add_argument("--zoom", type=int, default=1)
    parser.add_argument("--aces", action="store_true")
    args = parser.parse_args()
    look = aces if args.aces else shown
    truth = load(args.truth)
    images = [truth] + [load(path) for path in args.images]
    for path, image in zip(args.images, images[1:]):
        if image.shape != truth.shape:
            sizes = [f"{i.shape[1]}x{i.shape[0]}" for i in (image, truth)]
            parser.error(f"{path} is {sizes[0]}, but {args.truth} is {sizes[1]}")
        whole, worst = error(shown(image), shown(truth))
        light = image.sum() / truth.sum()
        print(f"{path:32} error {whole:5.2f}   worst tenth {worst:5.2f}   light {100 * light:5.1f}%")
    if args.png:
        x, y, w, h = (int(n) for n in args.crop.split(",")) if args.crop else (0, 0, truth.shape[1], truth.shape[0])
        row = np.concatenate([look(i)[y:y + h, x:x + w] for i in images], 1)
        out = Image.fromarray(row.round().astype(np.uint8))
        out.resize((out.width * args.zoom, out.height * args.zoom), Image.NEAREST).save(args.png)
