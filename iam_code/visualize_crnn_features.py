"""
One train + one test IAM word: raw image vs CNN feature map (WordCRNN.cnn output).

Uses the same split and preprocessing as train_word_crnn.py.
Run from this directory:  python visualize_crnn_features.py [--weights PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split

import train_word_crnn as crnn

OUT_DEFAULT = Path(__file__).resolve().parent / "crnn_feature_viz.png"


def one_train_one_test() -> tuple[tuple[Path, str], tuple[Path, str], int]:
    samples = crnn.collect_labeled_paths()
    samples = [(p, t) for p, t in samples if 0 < len(t) <= crnn.MAX_SEQ_LEN]
    rng = np.random.default_rng(crnn.RANDOM_STATE)
    cap = min(crnn.MAX_WORD_IMAGES, len(samples))
    pick = rng.choice(len(samples), size=cap, replace=False)
    samples = [samples[int(i)] for i in pick]

    char_list, _ = crnn.build_charset(samples)
    n_classes = len(char_list)

    paths = [p for p, _ in samples]
    texts = [t for _, t in samples]
    idx = np.arange(len(paths))
    tr_i, te_i = train_test_split(
        idx, test_size=crnn.TEST_FRACTION, random_state=crnn.RANDOM_STATE
    )
    paths_tr = [paths[i] for i in tr_i]
    paths_te = [paths[i] for i in te_i]
    texts_tr = [texts[i] for i in tr_i]
    texts_te = [texts[i] for i in te_i]
    return (paths_tr[0], texts_tr[0]), (paths_te[0], texts_te[0]), n_classes


def load_weights(model: torch.nn.Module, path: Path, device: torch.device) -> None:
    blob = torch.load(path, map_location=device)
    if isinstance(blob, dict):
        if "state_dict" in blob:
            blob = blob["state_dict"]
        elif "model" in blob:
            blob = blob["model"]
    model.load_state_dict(blob, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize WordCRNN CNN features for 1 train + 1 test image.")
    parser.add_argument("--weights", type=Path, default=None, help="Optional model state_dict (.pt)")
    parser.add_argument("-o", "--out", type=Path, default=OUT_DEFAULT, help="Output PNG path")
    args = parser.parse_args()

    crnn.set_seed(crnn.RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (path_tr, label_tr), (path_te, label_te), n_classes = one_train_one_test()

    img_tr = crnn.load_gray_tensor(path_tr)
    img_te = crnn.load_gray_tensor(path_te)
    x = torch.from_numpy(np.stack([img_tr, img_te])).to(device)

    model = crnn.WordCRNN(n_classes).to(device)
    if args.weights is not None:
        if not args.weights.is_file():
            raise SystemExit(f"weights file not found: {args.weights}")
        load_weights(model, args.weights, device)
    else:
        print("note: no --weights; CNN activations are from a randomly initialized model.")

    model.eval()
    with torch.no_grad():
        z = model.cnn(x)
    # (N, C, H, W) → average channels → 2D map matching CTC width bins
    feat = z.mean(dim=1).cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(10, 5))
    rows = [
        (img_tr[0], feat[0], f"train — {label_tr}"),
        (img_te[0], feat[1], f"test — {label_te}"),
    ]
    for row, (im, fm, title) in enumerate(rows):
        axes[row, 0].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(title)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(fm, cmap="magma", aspect="auto")
        axes[row, 1].set_title("CNN output: mean over 128 channels")
        axes[row, 1].set_ylabel("height (after pool)")
        axes[row, 1].set_xlabel("width (time steps)")

    fig.suptitle("Input (left) vs WordCRNN.cnn feature map (right)", fontsize=11)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
