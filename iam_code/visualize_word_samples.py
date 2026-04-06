"""
Show 2 IAM word images from the train split and 2 from the test split.
Uses the same labeling, filtering, subsampling, and train_test_split as train_word.py.
Each subplot is titled with the ground-truth character sequence.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# Allow `python path/to/visualize_word_samples.py` from any cwd.
_IAM_CODE = Path(__file__).resolve().parent
if str(_IAM_CODE) not in sys.path:
    sys.path.insert(0, str(_IAM_CODE))

from train_word import (  # noqa: E402
    MAX_SEQ_LEN,
    MAX_WORD_IMAGES,
    RANDOM_STATE,
    TEST_FRACTION,
    collect_labeled_paths,
)

NUM_PER_SPLIT = 2


def sanitize_filename(text: str, max_len: int = 100) -> str:
    """Filesystem-safe stem from transcript (collisions possible for identical words)."""
    s = re.sub(r"[^\w\-. ]+", "_", text, flags=re.UNICODE)
    s = re.sub(r"\s+", "_", s).strip("_")
    return (s or "empty")[:max_len]


def main() -> None:
    np.random.seed(RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)

    samples = collect_labeled_paths()
    samples = [(p, t) for p, t in samples if 0 < len(t) <= MAX_SEQ_LEN]
    if MAX_WORD_IMAGES is not None and len(samples) > MAX_WORD_IMAGES:
        idx = np.random.choice(len(samples), size=MAX_WORD_IMAGES, replace=False)
        samples = [samples[i] for i in idx]

    paths = [p for p, _ in samples]
    texts = [t for _, t in samples]
    idx_all = np.arange(len(paths))
    tr_i, te_i = train_test_split(idx_all, test_size=TEST_FRACTION, random_state=RANDOM_STATE)

    n_tr = min(NUM_PER_SPLIT, len(tr_i))
    n_te = min(NUM_PER_SPLIT, len(te_i))
    pick_tr = rng.choice(tr_i, size=n_tr, replace=False) if n_tr else np.array([], dtype=int)
    pick_te = rng.choice(te_i, size=n_te, replace=False) if n_te else np.array([], dtype=int)

    ncols = max(n_tr, n_te, 1)
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 5.5), squeeze=False)
    fig.suptitle("IAM words (titles = ground-truth transcripts)")

    for col in range(ncols):
        if col < n_tr:
            ax = axes[0, col]
            i = int(pick_tr[col])
            img = Image.open(paths[i]).convert("L")
            ax.imshow(np.asarray(img), cmap="gray")
            ax.set_title(texts[i], fontsize=11)
            ax.axis("off")
        else:
            axes[0, col].axis("off")

        if col < n_te:
            ax = axes[1, col]
            i = int(pick_te[col])
            img = Image.open(paths[i]).convert("L")
            ax.imshow(np.asarray(img), cmap="gray")
            ax.set_title(texts[i], fontsize=11)
            ax.axis("off")
        else:
            axes[1, col].axis("off")

    axes[0, 0].set_ylabel("train", fontsize=12)
    axes[1, 0].set_ylabel("test", fontsize=12)

    plt.tight_layout()
    out_png = _IAM_CODE / "iam_word_samples_preview.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {out_png}")

    out_dir = _IAM_CODE / "iam_word_sample_images"
    out_dir.mkdir(exist_ok=True)
    for split_name, picks in (("train", pick_tr), ("test", pick_te)):
        for k, i in enumerate(picks):
            i = int(i)
            stem = sanitize_filename(texts[i])
            fp = out_dir / f"{split_name}_{k}_{stem}.png"
            Image.open(paths[i]).convert("L").save(fp)
            print(f"Saved: {fp}")


if __name__ == "__main__":
    main()
