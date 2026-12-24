"""Compares renders from the `dof_eval` example with a ground truth.

    python3 report/compare.py out/truth.hdr16 out/new.hdr16 out/old.hdr16 [--png out/compare.png]
        [--crop X,Y,W,H] [--zoom N]

Prints each image's error against the first: the root mean square difference of the tonemapped
images, on a scale of 0 to 255, over the whole image and over the worst tenth of its 16x16 blocks,
and the image's total light as a share of the truth's. `--png` saves them side by side.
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
    args = parser.parse_args()
    truth = load(args.truth)
    images = [truth] + [load(path) for path in args.images]
    for path, image in zip(args.images, images[1:]):
        whole, worst = error(shown(image), shown(truth))
        light = image.sum() / truth.sum()
        print(f"{path:32} error {whole:5.2f}   worst tenth {worst:5.2f}   light {100 * light:5.1f}%")
    if args.png:
        x, y, w, h = (int(n) for n in args.crop.split(",")) if args.crop else (0, 0, truth.shape[1], truth.shape[0])
        row = np.concatenate([shown(i)[y:y + h, x:x + w] for i in images], 1)
        out = Image.fromarray(row.round().astype(np.uint8))
        out.resize((out.width * args.zoom, out.height * args.zoom), Image.NEAREST).save(args.png)
