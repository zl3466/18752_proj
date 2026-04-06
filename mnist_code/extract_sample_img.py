import struct
from pathlib import Path

from PIL import Image

DATA = Path("/home/zl3466/Documents/cmu/18749/proj/data_minst")
OUT = Path("/home/zl3466/Documents/cmu/18749/proj/data_minst/samples")
N = 10


def read_images(path):
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"bad magic {magic}")
        buf = f.read()
    return rows, cols, n, buf


def read_labels(path):
    with open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"bad magic {magic}")
        return n, f.read()


def save_png(path, w, h, pixels):
    Image.frombytes("L", (w, h), pixels).save(path)


def extract(split, img_path, lbl_path):
    rows, cols, n_img, pixels = read_images(img_path)
    n_lbl, labels = read_labels(lbl_path)
    if n_img != n_lbl:
        raise ValueError("image/label count mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(min(N, n_img)):
        off = i * rows * cols
        y = labels[i]
        save_png(OUT / f"{split}_{i:02d}_label{y}.png", cols, rows, pixels[off : off + rows * cols])


def main():
    extract("train", DATA / "train-images.idx3-ubyte", DATA / "train-labels.idx1-ubyte")
    extract("test", DATA / "t10k-images.idx3-ubyte", DATA / "t10k-labels.idx1-ubyte")


if __name__ == "__main__":
    main()
