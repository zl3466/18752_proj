"""
IAM: predict the full word transcript from one HOG vector of the whole word image.
MultiOutputClassifier(MLP): one multiclass head per sequence slot (fixed max length + PAD).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from tqdm import tqdm

# --- paths ---
WORDS_DIR = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/words")
XML_DIR = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/xml")

# --- knobs ---
MAX_WORD_IMAGES = 2500  # None = use every word that has a PNG
MAX_SEQ_LEN = 24  # truncate longer ground-truth words; pad shorter with PAD
TEST_FRACTION = 0.2
RANDOM_STATE = 42
MLP_MAX_ITER = 150

# Whole word resized into this canvas before HOG (wide box fits IAM words).
IMG_H, IMG_W = 96, 256
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

# PAD must be a string that never appears in IAM transcripts
PAD = "\0"


def word_id_to_png_path(word_id: str) -> Path:
    parts = word_id.rsplit("-", 2)
    if len(parts) < 3:
        raise ValueError(f"bad word id: {word_id}")
    form_id = parts[0]
    page_prefix = form_id.split("-", 1)[0]
    return WORDS_DIR / page_prefix / form_id / f"{word_id}.png"


def parse_words_xml(xml_path: Path) -> list[tuple[str, str]]:
    raw = xml_path.read_bytes()
    try:
        root = ET.fromstring(raw)
        out: list[tuple[str, str]] = []
        for w in root.iter("word"):
            wid = w.attrib.get("id")
            text = w.attrib.get("text")
            if wid and text is not None and text.strip():
                out.append((wid, text.strip()))
        return out
    except Exception:
        pass
    text = raw.decode("iso-8859-1", errors="replace")
    out = []
    for m in re.finditer(r"<word\b([^>]+)>", text):
        blob = m.group(1)
        id_m = re.search(r'\bid="([^"]+)"', blob)
        tx_m = re.search(r'\btext="([^"]*)"', blob)
        if id_m and tx_m and tx_m.group(1).strip():
            out.append((id_m.group(1), tx_m.group(1).strip()))
    return out


def collect_labeled_paths() -> list[tuple[Path, str]]:
    pairs: list[tuple[Path, str]] = []
    for xml_path in sorted(XML_DIR.glob("*.xml")):
        for wid, label in parse_words_xml(xml_path):
            p = word_id_to_png_path(wid)
            if p.is_file():
                pairs.append((p, label))
    return pairs


def build_charset(samples: list[tuple[Path, str]]) -> tuple[list[str], dict[str, int]]:
    """Ordered class list: PAD at index 0, then remaining chars sorted (same C at every slot)."""
    seen: set[str] = set()
    for _, t in samples:
        for ch in t:
            seen.add(ch)
    chars = sorted(seen)
    chars.insert(0, PAD)
    return chars, {c: i for i, c in enumerate(chars)}


def encode_seq(text: str, char_to_i: dict[str, int], L: int) -> np.ndarray:
    """Length-L row of class indices; PAD fill; text longer than L is truncated."""
    row = np.full(L, char_to_i[PAD], dtype=np.int64)
    for i, ch in enumerate(text[:L]):
        row[i] = char_to_i[ch]
    return row


def decode_seq(row: np.ndarray, chars: list[str]) -> str:
    """Stop at first PAD (one predicted class index per slot)."""
    out: list[str] = []
    for k in row:
        c = chars[int(k)]
        if c == PAD:
            break
        out.append(c)
    return "".join(out)


def load_gray_fixed_size(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape
    scale = min(IMG_H / h, IMG_W / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    im = Image.fromarray((arr * 255).astype(np.uint8), mode="L").resize((nw, nh), Image.BILINEAR)
    canvas = np.ones((IMG_H, IMG_W), dtype=np.float32)
    oh, ow = np.asarray(im).shape
    y0, x0 = (IMG_H - oh) // 2, (IMG_W - ow) // 2
    canvas[y0 : y0 + oh, x0 : x0 + ow] = np.asarray(im, dtype=np.float32) / 255.0
    return canvas


def hog_feature(gray: np.ndarray) -> np.ndarray:
    return hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
        block_norm="L2-Hys",
    )


def build_X(paths: list[Path]) -> np.ndarray:
    rows: list[np.ndarray] = []
    for p in tqdm(paths, desc="HOG features", unit="img"):
        rows.append(hog_feature(load_gray_fixed_size(p)))
    return np.stack(rows)


def bernoulli_mean_var_from_y(y: np.ndarray, n_classes: int) -> float:
    """Mean p(1-p) over all (slot, class) marginals from train targets (one-hot stats)."""
    L = y.shape[1]
    var_sum = 0.0
    count = 0
    for j in range(L):
        p = np.bincount(y[:, j], minlength=n_classes).astype(np.float64)
        p /= max(p.sum(), 1.0)
        var_sum += float(np.sum(p * (1.0 - p)))
        count += n_classes
    return var_sum / max(count, 1)


def nmse_sequence(y_true: np.ndarray, prob_per_slot: list[np.ndarray], sigma2: float) -> float:
    """Mean squared error vs one-hot, averaged over samples/slots/classes; / sigma2."""
    n, L = y_true.shape
    c = prob_per_slot[0].shape[1]
    oh = np.zeros((n, L, c), dtype=np.float64)
    for j in range(L):
        oh[np.arange(n), j, y_true[:, j]] = 1.0
    pr = np.stack(prob_per_slot, axis=1)
    mse = float(np.mean((oh - pr) ** 2))
    return mse / (sigma2 + 1e-12)


def main():
    np.random.seed(RANDOM_STATE)
    samples = collect_labeled_paths()
    samples = [(p, t) for p, t in samples if len(t) > 0 and len(t) <= MAX_SEQ_LEN]
    if MAX_WORD_IMAGES is not None and len(samples) > MAX_WORD_IMAGES:
        idx = np.random.choice(len(samples), size=MAX_WORD_IMAGES, replace=False)
        samples = [samples[i] for i in idx]

    paths = [p for p, _ in samples]
    texts = [t for _, t in samples]
    char_list, char_to_i = build_charset(samples)
    n_classes = len(char_list)
    L = MAX_SEQ_LEN

    y = np.stack([encode_seq(t, char_to_i, L) for t in texts])

    idx = np.arange(len(paths))
    tr_i, te_i = train_test_split(idx, test_size=TEST_FRACTION, random_state=RANDOM_STATE)
    paths_tr, paths_te = [paths[i] for i in tr_i], [paths[i] for i in te_i]
    y_tr, y_te = y[tr_i], y[te_i]
    texts_te = [texts[i] for i in te_i]

    print(f"words: {len(paths)}  |  alphabet size (incl. PAD): {n_classes}  |  seq len: {L}")
    print("HOG + per-slot MLP (sklearn 1.8+; one classifier per sequence position)...")

    X_tr = build_X(paths_tr)
    X_te = build_X(paths_te)
    scaler = StandardScaler()
    X_trs = scaler.fit_transform(X_tr)
    X_tes = scaler.transform(X_te)

    # sklearn 1.8+ MLPClassifier rejects 2D class targets; MultiOutputClassifier fits one MLP per column.
    base_mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256),
        activation="relu",
        solver="adam",
        max_iter=MLP_MAX_ITER,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=12,
        batch_size=256,
    )
    mlp = MultiOutputClassifier(base_mlp, n_jobs=-1)
    print("Fitting MultiOutput MLP...", flush=True)
    mlp.fit(X_trs, y_tr)
    iters = max(est.n_iter_ for est in mlp.estimators_)
    loss0 = getattr(mlp.estimators_[0], "loss_", None)
    if loss0 is not None:
        print(f"MLP: max n_iter_ across slots = {iters}, loss (slot 0) = {loss0:.5f}")

    y_pred = mlp.predict(X_tes)
    pred_strs = [decode_seq(y_pred[i], char_list) for i in range(len(y_pred))]
    seq_acc = float(np.mean([p == g for p, g in zip(pred_strs, texts_te)]))
    char_hits, char_tot = 0, 0
    for g, p in zip(texts_te, pred_strs):
        for k in range(min(len(g), len(p))):
            char_hits += int(g[k] == p[k])
            char_tot += 1
        char_tot += abs(len(g) - len(p))

    sigma2 = bernoulli_mean_var_from_y(y_tr, n_classes)
    probs = mlp.predict_proba(X_tes)
    nmse = nmse_sequence(y_te, probs, sigma2)

    print(f"exact sequence acc     = {seq_acc:.4f}")
    print(f"char acc (pos matches) = {char_hits / max(char_tot, 1):.4f}")
    print(f"NMSE (one-hot vs prob, / mean slot-class p(1-p) train) = {nmse:.4f}")


if __name__ == "__main__":
    main()
