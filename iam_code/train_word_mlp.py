"""
IAM: predict the full word transcript from one HOG vector of the whole word image.
PyTorch MLP: logits shaped (batch, seq_len, n_classes); cross-entropy per slot.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# --- paths ---
WORDS_DIR         = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/words")
XML_DIR           = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/xml")
FEATURE_DIR       = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/features/hog")
CURVES_PATH       = Path(__file__).resolve().parent / "train_word_torch_curves.png"
TEST_MLP_LOG_PATH = Path(__file__).resolve().parent / "test_mlp" / "log.txt"

# --- params ---
MAX_WORD_IMAGES     = 25000
MAX_SEQ_LEN         = 24
TEST_FRACTION       = 0.1
RANDOM_STATE        = 42
NUM_EPOCHS          = 150
BATCH_SIZE          = 128
LEARNING_RATE       = 3e-4
TEST_EVERY          = 500
DEVICE              = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_H, IMG_W        = 96, 256
HOG_ORIENTATIONS    = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)

PAD = "\0"  # never appears in IAM transcripts


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def word_id_to_png_path(word_id: str) -> Path:
    parts       = word_id.rsplit("-", 2)
    form_id     = parts[0]
    page_prefix = form_id.split("-", 1)[0]
    return WORDS_DIR / page_prefix / form_id / f"{word_id}.png"


def parse_words_xml(xml_path: Path) -> list[tuple[str, str]]:
    root = ET.fromstring(xml_path.read_bytes())
    out: list[tuple[str, str]] = []
    for w in root.iter("word"):
        wid  = w.attrib.get("id")
        text = w.attrib.get("text")
        if wid and text and text.strip():
            out.append((wid, text.strip()))
    return out


def collect_labeled_paths() -> list[tuple[Path, str]]:
    pairs: list[tuple[Path, str]] = []
    for xml_path in sorted(XML_DIR.glob("*.xml")):
        for wid, label in parse_words_xml(xml_path):
            p = word_id_to_png_path(wid)
            if p.is_file():
                pairs.append((p, label))
    return pairs


# ---------------------------------------------------------------------------
# Alphabet / sequence encoding
# ---------------------------------------------------------------------------

def build_charset(samples: list[tuple[Path, str]]) -> tuple[list[str], dict[str, int]]:
    """PAD at index 0, then remaining chars sorted."""
    seen: set[str] = set()
    for _, t in samples:
        seen.update(t)
    chars = [PAD] + sorted(seen)
    return chars, {c: i for i, c in enumerate(chars)}


def encode_seq(text: str, char_to_i: dict[str, int], L: int) -> np.ndarray:
    row = np.full(L, char_to_i[PAD], dtype=np.int64)
    for i, ch in enumerate(text[:L]):
        row[i] = char_to_i[ch]
    return row


def decode_seq(row: np.ndarray, char_list: list[str]) -> str:
    """Strip trailing PADs, but don't break on mid-sequence PAD."""
    out = []
    for k in row:
        c = char_list[int(k)]
        if c != PAD:
            out.append(c)
    return "".join(out)


# ---------------------------------------------------------------------------
# HOG features
# ---------------------------------------------------------------------------

def load_gray_fixed_size(path: Path) -> np.ndarray:
    img    = Image.open(path).convert("L")
    arr    = np.asarray(img, dtype=np.float32) / 255.0
    h, w   = arr.shape
    scale  = min(IMG_H / h, IMG_W / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    im     = Image.fromarray((arr * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    canvas = np.ones((IMG_H, IMG_W), dtype=np.float32)
    oh, ow = np.asarray(im).shape
    y0, x0 = (IMG_H - oh) // 2, (IMG_W - ow) // 2
    canvas[y0:y0 + oh, x0:x0 + ow] = np.asarray(im, dtype=np.float32) / 255.0
    return canvas


def load_or_save_hog(png_path: Path) -> np.ndarray:
    pc0, pc1 = HOG_PIXELS_PER_CELL
    cb0, cb1 = HOG_CELLS_PER_BLOCK
    tag       = f"{IMG_H}x{IMG_W}_o{HOG_ORIENTATIONS}_pc{pc0}x{pc1}_cb{cb0}x{cb1}"
    rel       = png_path.resolve().relative_to(WORDS_DIR.resolve())
    feat_path = FEATURE_DIR / tag / rel.with_suffix(".npy")
    if feat_path.is_file():
        return np.load(feat_path)
    vec = hog(
        load_gray_fixed_size(png_path),
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True,
        block_norm="L2-Hys",
    ).astype(np.float32)
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(feat_path, vec)
    return vec


def build_X(paths: list[Path]) -> np.ndarray:
    return np.stack([load_or_save_hog(p) for p in tqdm(paths, desc="HOG features", unit="img")])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def bernoulli_mean_var(y: np.ndarray, n_classes: int) -> float:
    """Mean p(1-p) over all (slot, class) marginals — normalises NMSE."""
    L, total, count = y.shape[1], 0.0, 0
    for j in range(L):
        p = np.bincount(y[:, j], minlength=n_classes).astype(np.float64)
        p /= p.sum()
        total += float(np.sum(p * (1.0 - p)))
        count += n_classes
    return total / count


def nmse_sequence(y_true: np.ndarray, prob_per_slot: list[np.ndarray], sigma2: float) -> float:
    n, L = y_true.shape
    c    = prob_per_slot[0].shape[1]
    oh   = np.zeros((n, L, c), dtype=np.float64)
    for j in range(L):
        oh[np.arange(n), j, y_true[:, j]] = 1.0
    pr = np.stack(prob_per_slot, axis=1)
    return float(np.mean((oh - pr) ** 2)) / (sigma2 + 1e-12)


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for ca in a:
        ndp = [dp[0] + 1]
        for j, cb in enumerate(b):
            ndp.append(min(ndp[-1] + 1, dp[j + 1] + 1, dp[j] + (ca != cb)))
        dp = ndp
    return dp[-1]

def sequence_accuracies(
    logits_all: torch.Tensor,
    texts: list[str],
    char_list: list[str],
) -> tuple[float, float]:
    y_pred = logits_all.argmax(dim=-1).numpy()
    seq_hits = 0
    total_chars, total_edits = 0, 0
    for i, gt_text in enumerate(texts):
        pred_text    = decode_seq(y_pred[i], char_list)
        seq_hits    += int(pred_text == gt_text)
        total_edits += edit_distance(pred_text, gt_text)
        total_chars += len(gt_text)
    cer = total_edits / max(total_chars, 1)
    return seq_hits / len(texts), max(0.0, 1.0 - cer)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class WordMLP(nn.Module):
    def __init__(self, in_dim: int, n_slots: int, n_classes: int) -> None:
        super().__init__()
        self.n_slots   = n_slots
        self.n_classes = n_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_slots * n_classes),
        )
        # push PAD logit down at init — prevents all-empty predictions early in training
        with torch.no_grad():
            self.net[-1].bias.reshape(n_slots, n_classes)[:, 0] -= 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1, self.n_slots, self.n_classes)


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_split(
    model: nn.Module,
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    texts: list[str],
    char_list: list[str],
    y_np: np.ndarray,
    n_classes: int,
    L: int,
    sigma2: float,
    pad_idx: int,
) -> tuple[float, float, float, float]:
    """Returns (seq_acc, char_acc, nmse, mean_ce_per_slot)."""
    model.eval()
    chunks: list[torch.Tensor] = []
    ce_sum, n = 0.0, X_t.size(0)
    for start in range(0, n, BATCH_SIZE):
        bx = X_t[start:start + BATCH_SIZE].to(DEVICE)
        by = y_t[start:start + BATCH_SIZE].to(DEVICE)
        logits  = model(bx)
        ce_sum += F.cross_entropy(
            logits.reshape(-1, n_classes),
            by.reshape(-1),
            ignore_index=pad_idx,
            reduction="sum",
        ).item()
        chunks.append(logits.cpu())
    model.train()

    logits_all        = torch.cat(chunks, dim=0)    # CPU
    seq_acc, char_acc = sequence_accuracies(logits_all, texts, char_list)
    prob_per_slot     = [F.softmax(logits_all, dim=-1)[:, j, :].numpy() for j in range(L)]
    nmse              = nmse_sequence(y_np, prob_per_slot, sigma2)
    return seq_acc, char_acc, nmse, ce_sum / (n * L)


# ---------------------------------------------------------------------------
# Plotting / logging
# ---------------------------------------------------------------------------

def save_training_curves(
    loss_steps: list[int], loss_vals: list[float],
    acc_steps: list[int],
    train_seq: list[float], test_seq: list[float],
    train_char: list[float], test_char: list[float],
    path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 8))
    axes[0].plot(loss_steps, loss_vals, lw=0.8, color="C0")
    axes[0].set_ylabel("batch CE")
    axes[0].set_title("Training loss")
    axes[1].plot(acc_steps, train_seq, label="train", color="C0")
    axes[1].plot(acc_steps, test_seq,  label="test",  color="C1")
    axes[1].set_ylabel("sequence acc")
    axes[1].legend()
    axes[1].set_title("Sequence accuracy")
    axes[2].plot(acc_steps, train_char, label="train", color="C0")
    axes[2].plot(acc_steps, test_char,  label="test",  color="C1")
    axes[2].set_ylabel("char acc (1-CER)")
    axes[2].set_xlabel("step")
    axes[2].legend()
    axes[2].set_title("Character accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def append_log(line: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    set_seed(RANDOM_STATE)
    print(f"device: {DEVICE}")

    # --- collect & subsample ---
    samples = collect_labeled_paths()
    samples = [(p, t) for p, t in samples if 0 < len(t) <= MAX_SEQ_LEN]
    rng     = np.random.default_rng(RANDOM_STATE)
    pick    = rng.choice(len(samples), size=min(MAX_WORD_IMAGES, len(samples)), replace=False)
    samples = [samples[int(i)] for i in pick]

    paths = [p for p, _ in samples]
    texts = [t for _, t in samples]
    char_list, char_to_i = build_charset(samples)
    pad_idx   = char_to_i[PAD]
    n_classes = len(char_list)
    L         = MAX_SEQ_LEN
    print(f"words: {len(paths)}  |  alphabet (incl PAD): {n_classes}  |  seq len: {L}")

    y = np.stack([encode_seq(t, char_to_i, L) for t in texts])

    # --- split ---
    tr_i, te_i = train_test_split(np.arange(len(paths)), test_size=TEST_FRACTION, random_state=RANDOM_STATE)
    paths_tr   = [paths[i] for i in tr_i]
    paths_te   = [paths[i] for i in te_i]
    y_tr, y_te = y[tr_i], y[te_i]
    texts_tr   = [texts[i] for i in tr_i]
    texts_te   = [texts[i] for i in te_i]

    # --- features ---
    scaler = StandardScaler()
    X_trs  = scaler.fit_transform(build_X(paths_tr)).astype(np.float32)
    X_tes  = scaler.transform(build_X(paths_te)).astype(np.float32)
    dead   = (scaler.scale_ == 0).sum()
    if dead:
        print(f"  zero-variance HOG dims: {dead}")

    X_tr_t = torch.from_numpy(X_trs)
    y_tr_t = torch.from_numpy(y_tr)
    X_te_t = torch.from_numpy(X_tes)
    y_te_t = torch.from_numpy(y_te)
    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
        num_workers=0,
    )

    sigma2 = bernoulli_mean_var(y_tr, n_classes)

    # --- model ---
    model     = WordMLP(X_trs.shape[1], L, n_classes).to(DEVICE)
    opt       = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NUM_EPOCHS)

    # --- history ---
    loss_steps: list[int]        = []
    loss_vals: list[float]       = []
    acc_steps: list[int]         = []
    train_seq_hist: list[float]  = []
    test_seq_hist: list[float]   = []
    train_char_hist: list[float] = []
    test_char_hist: list[float]  = []
    last: dict                   = {}

    def run_eval(step: int, epoch: int) -> None:
        tr_seq, tr_char, _, tr_loss = eval_split(
            model, X_tr_t, y_tr_t, texts_tr, char_list, y_tr, n_classes, L, sigma2, pad_idx)
        seq, char, nmse, te_loss = eval_split(
            model, X_te_t, y_te_t, texts_te, char_list, y_te, n_classes, L, sigma2, pad_idx)
        acc_steps.append(step)
        train_seq_hist.append(tr_seq);   test_seq_hist.append(seq)
        train_char_hist.append(tr_char); test_char_hist.append(char)
        last.update(tr_seq=tr_seq, tr_char=tr_char, tr_loss=tr_loss,
                    seq=seq, char=char, nmse=nmse, te_loss=te_loss)
        line = (
            f"[step {step}] "
            f"train loss={tr_loss:.5f} seq={tr_seq:.4f} char={tr_char:.4f} | "
            f"test  loss={te_loss:.5f} seq={seq:.4f} char={char:.4f} nmse={nmse:.4f}"
        )
        pbar.write(line)
        append_log(line, TEST_MLP_LOG_PATH)
        pbar.set_postfix(epoch=f"{epoch}/{NUM_EPOCHS}", loss=f"{loss_vals[-1]:.4f}", test_seq=f"{seq:.3f}")

    # --- training loop ---
    model.train()
    pbar        = tqdm(total=NUM_EPOCHS * len(loader), desc="train", unit="step")
    global_step = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(
                logits.reshape(-1, n_classes),
                yb.reshape(-1)
            )
            loss.backward()
            opt.step()

            global_step += 1
            loss_steps.append(global_step)
            loss_vals.append(float(loss.item()))
            pbar.set_postfix(epoch=f"{epoch}/{NUM_EPOCHS}", loss=f"{loss.item():.4f}")
            pbar.update(1)

            if global_step % TEST_EVERY == 0:
                run_eval(global_step, epoch)

        scheduler.step()

    pbar.close()

    if not acc_steps or acc_steps[-1] != global_step:
        run_eval(global_step, NUM_EPOCHS)

    append_log(
        f"[step {global_step}] (final) "
        f"train loss={last['tr_loss']:.5f} seq={last['tr_seq']:.4f} char={last['tr_char']:.4f} | "
        f"test  loss={last['te_loss']:.5f} seq={last['seq']:.4f} char={last['char']:.4f} nmse={last['nmse']:.4f}",
        TEST_MLP_LOG_PATH,
    )

    save_training_curves(
        loss_steps, loss_vals,
        acc_steps, train_seq_hist, test_seq_hist, train_char_hist, test_char_hist,
        CURVES_PATH,
    )
    print(f"\nsaved curves → {CURVES_PATH}")
    print(f"test loss (mean/slot) = {last['te_loss']:.5f}")
    print(f"exact sequence acc    = {last['seq']:.4f}")
    print(f"char acc (1 - CER)    = {last['char']:.4f}")
    print(f"NMSE                  = {last['nmse']:.4f}")


if __name__ == "__main__":
    main()