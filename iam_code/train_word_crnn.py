"""
word recognition with a small CRNN (image -> CNN -> BiLSTM -> linear) and CTC loss.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import editdistance
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORDS_DIR = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/words")
XML_DIR   = Path("/home/zl3466/Documents/cmu/18749/proj/data/iam/xml")
CURVES_PATH = Path(__file__).resolve().parent / "train_word_crnn_curves.png"
TEST_DIR    = Path(__file__).resolve().parent / "test"
TEST_VIZ_DIR = TEST_DIR / "visualization"
TEST_LOG_PATH = TEST_DIR / "log.txt"

# ---------------------------------------------------------------------------
# params
# ---------------------------------------------------------------------------
MAX_WORD_IMAGES = 25000
MAX_SEQ_LEN     = 24
TEST_FRACTION   = 0.1
RANDOM_STATE    = 42
NUM_EPOCHS      = 150
BATCH_SIZE      = 128
LEARNING_RATE   = 3e-4          # slightly lower; safe with or without BN
GRAD_CLIP       = 5.0           # max-norm for gradient clipping
TEST_EVERY      = 500
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_H, IMG_W    = 96, 256
# CTC requires T >= 2*L - 1 for worst-case (all-repeat) labels.
# MAX_SEQ_LEN=24  →  2*24-1 = 47  →  64 is safe.
CTC_TIME_STEPS  = 64
CNN_POOL_HEIGHT = 4             # height after AdaptiveAvgPool; LSTM sees 128*4 = 512 features/step


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def word_id_to_png_path(word_id: str) -> Path:
    parts = word_id.rsplit("-", 2)
    if len(parts) < 3:
        raise ValueError(f"bad word id: {word_id}")
    form_id     = parts[0]
    page_prefix = form_id.split("-", 1)[0]
    return WORDS_DIR / page_prefix / form_id / f"{word_id}.png"


def parse_words_xml(xml_path: Path) -> list[tuple[str, str]]:
    root = ET.fromstring(xml_path.read_bytes())
    out: list[tuple[str, str]] = []
    for w in root.iter("word"):
        wid  = w.attrib.get("id")
        text = w.attrib.get("text")
        if wid and text is not None and text.strip():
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


def build_charset(samples: list[tuple[Path, str]]) -> tuple[list[str], dict[str, int]]:
    """Index 0 = CTC blank; character labels occupy indices 1 … C-1."""
    seen: set[str] = set()
    for _, t in samples:
        seen.update(t)
    chars     = sorted(seen)
    char_list = ["\0"] + chars                        # index 0 = blank
    char_to_i = {c: i + 1 for i, c in enumerate(chars)}
    return char_list, char_to_i


def load_gray_tensor(path: Path) -> np.ndarray:
    """Load image as float32 (1, IMG_H, IMG_W), white-padded, aspect-preserving."""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w   = arr.shape
    scale  = min(IMG_H / h, IMG_W / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    im     = Image.fromarray((arr * 255).astype(np.uint8), mode="L").resize(
                 (nw, nh), Image.BILINEAR
             )
    canvas = np.ones((IMG_H, IMG_W), dtype=np.float32)
    oh, ow = np.asarray(im).shape
    y0, x0 = (IMG_H - oh) // 2, (IMG_W - ow) // 2
    canvas[y0 : y0 + oh, x0 : x0 + ow] = np.asarray(im, dtype=np.float32) / 255.0
    return canvas[np.newaxis, :, :]


def build_images(paths: list[Path]) -> np.ndarray:
    rows = [load_gray_tensor(p) for p in tqdm(paths, desc="load images", unit="img")]
    return np.stack(rows)


def encode_targets_padded(
    texts: list[str], char_to_i: dict[str, int], max_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pad with -1 (not blank=0) so pad tokens can never leak into CTC as blank."""
    y    = np.full((len(texts), max_len), -1, dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        lens[i] = len(t)
        for j, ch in enumerate(t):
            y[i, j] = char_to_i[ch]
    return y, lens


def ctc_targets_flat(yb: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """2-D padded targets → 1-D concatenation of each row's valid labels (nn.CTCLoss layout)."""
    return torch.cat([yb[i, : int(lb[i])] for i in range(yb.size(0))], dim=0)


# ---------------------------------------------------------------------------
# Decoding / metrics
# ---------------------------------------------------------------------------

def ctc_greedy_indices(log_probs: torch.Tensor) -> list[list[int]]:
    """(T, N, C) log-probs → per-sample CTC-collapsed index lists."""
    pred = log_probs.argmax(dim=-1).cpu().numpy()   # (T, N)
    _, n = pred.shape
    out: list[list[int]] = []
    for b in range(n):
        cur: list[int] = []
        prev = -1
        for p in pred[:, b]:
            p = int(p)
            if p == 0:          # blank resets repeat-collapse
                prev = -1
                continue
            if p == prev:
                continue
            cur.append(p)
            prev = p
        out.append(cur)
    return out


def indices_to_str(ids: list[int], char_list: list[str]) -> str:
    return "".join(char_list[i] for i in ids)


def sequence_metrics_from_ctc(
    log_probs: torch.Tensor,
    texts: list[str],
    char_list: list[str],
) -> tuple[float, float]:
    """
    Returns:
        seq_acc  – fraction of words decoded exactly correctly.
        mean_cer – mean character error rate (edit distance / |reference|).
    """
    preds     = ctc_greedy_indices(log_probs)
    pred_strs = [indices_to_str(p, char_list) for p in preds]
    seq_acc   = float(np.mean([p == g for p, g in zip(pred_strs, texts)]))
    cers      = [
        editdistance.eval(g, p) / max(len(g), 1)
        for g, p in zip(texts, pred_strs)
    ]
    return seq_acc, float(np.mean(cers))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class WordCRNN(nn.Module):
    """
    CNN backbone (with BN) → reshape → BiLSTM → FC → log-softmax.

    Pooling schedule (H starts at 96, W starts at 256):
        MaxPool2d(2,2)  → H=48, W=128
        MaxPool2d(2,2)  → H=24, W=64
        MaxPool2d(2,1)  → H=12, W=64
        MaxPool2d(2,1)  → H=6,  W=64
        AdaptiveAvgPool2d(CNN_POOL_HEIGHT=4, CTC_TIME_STEPS=64)
                        → H=4,  W=64

    LSTM input: 128 channels × 4 height = 512 features per time step.
    """

    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.n_classes = n_classes
        lstm_in = 128 * CNN_POOL_HEIGHT   # 512

        self.cnn = nn.Sequential(
            # Block 1 — full spatial pooling
            _conv_bn_relu(1,   32),
            nn.MaxPool2d((2, 2)),          # 96→48, 256→128

            # Block 2 — full spatial pooling
            _conv_bn_relu(32,  64),
            nn.MaxPool2d((2, 2)),          # 48→24, 128→64

            # Block 3 — height-only pooling (preserve width detail for CTC)
            _conv_bn_relu(64,  128),
            nn.MaxPool2d((2, 1)),          # 24→12

            # Block 4 — height-only pooling
            _conv_bn_relu(128, 128),
            nn.MaxPool2d((2, 1)),          # 12→6

            # Block 5 — no pooling, just more features
            _conv_bn_relu(128, 128),

            # Final: collapse to (CNN_POOL_HEIGHT, CTC_TIME_STEPS)
            nn.AdaptiveAvgPool2d((CNN_POOL_HEIGHT, CTC_TIME_STEPS)),
        )

        self.lstm = nn.LSTM(
            lstm_in, 256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc      = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W)
        z = self.cnn(x)                          # (N, 128, CNN_POOL_HEIGHT, T)
        n, c, h, w = z.shape
        z = z.reshape(n, c * h, w).transpose(1, 2)   # (N, T, 512)
        z, _ = self.lstm(z)                      # (N, T, 512)
        z = self.dropout(z)
        logits = self.fc(z)                      # (N, T, n_classes)
        # CTC expects (T, N, C)
        return F.log_softmax(logits, dim=-1).transpose(0, 1)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_forward_ctc(
    model: nn.Module,
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    lens_t: torch.Tensor,
    ctc: nn.CTCLoss,
) -> tuple[torch.Tensor, float]:
    model.eval()
    chunks: list[torch.Tensor] = []
    ctc_sum = 0.0
    n_total = 0
    for start in range(0, X_t.size(0), BATCH_SIZE):
        bx = X_t[start : start + BATCH_SIZE].to(DEVICE)
        by = y_t[start : start + BATCH_SIZE].to(DEVICE)
        bl = lens_t[start : start + BATCH_SIZE].to(DEVICE)
        logp = model(bx)
        tlen, bsz, _ = logp.shape
        il = torch.full((bsz,), tlen, dtype=torch.long, device=DEVICE)
        ctc_sum += ctc(logp, ctc_targets_flat(by, bl), il, bl).item() * bsz
        n_total += bsz
        chunks.append(logp.cpu())
    model.train()
    return torch.cat(chunks, dim=1), ctc_sum / n_total


def save_training_curves(
    loss_steps: list[int],
    loss_vals:  list[float],
    acc_steps:  list[int],
    train_seq:  list[float],
    test_seq:   list[float],
    train_cer:  list[float],
    test_cer:   list[float],
    path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 8))
    axes[0].plot(loss_steps, loss_vals, lw=0.8, color="C0")
    axes[0].set_ylabel("batch CTC loss")
    axes[0].set_title("Training loss")

    axes[1].plot(acc_steps, train_seq, label="train", color="C0")
    axes[1].plot(acc_steps, test_seq,  label="test",  color="C1")
    axes[1].set_ylabel("sequence accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].set_title("Sequence accuracy (higher = better)")

    axes[2].plot(acc_steps, train_cer, label="train", color="C0")
    axes[2].plot(acc_steps, test_cer,  label="test",  color="C1")
    axes[2].set_ylabel("mean CER")
    axes[2].set_xlabel("global step")
    axes[2].legend()
    axes[2].set_title("Character error rate — edit dist / |ref|  (lower = better)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved training curves → {path}")


@torch.no_grad()
def save_eval_visualization(
    model: nn.Module,
    x1: torch.Tensor,
    title: str,
    path: Path,
) -> None:
    """Save one row: raw image (left) vs mean CNN feature map (right). x1 shape (1, 1, H, W)."""
    training = model.training
    model.eval()
    xi = x1.to(DEVICE)
    z = model.cnn(xi)
    feat = z.mean(dim=1).squeeze(0).float().cpu().numpy()
    img = xi.squeeze(0).squeeze(0).float().cpu().numpy()
    if training:
        model.train()

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(title)
    axes[0].axis("off")
    axes[1].imshow(feat, cmap="magma", aspect="auto")
    axes[1].set_title("mean CNN channels")
    axes[1].axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def append_eval_log(line: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    set_seed(RANDOM_STATE)
    print(f"device: {DEVICE}")

    # ------------------------------------------------------------------
    # 1. Collect & filter samples
    # ------------------------------------------------------------------
    samples = collect_labeled_paths()
    samples = [(p, t) for p, t in samples if 0 < len(t) <= MAX_SEQ_LEN]

    rng  = np.random.default_rng(RANDOM_STATE)
    cap  = min(MAX_WORD_IMAGES, len(samples))
    pick = rng.choice(len(samples), size=cap, replace=False)
    samples = [samples[int(i)] for i in pick]

    paths = [p for p, _ in samples]
    texts = [t for _, t in samples]

    char_list, char_to_i = build_charset(samples)
    n_classes = len(char_list)

    # ------------------------------------------------------------------
    # 2. Train / test split
    # ------------------------------------------------------------------
    idx = np.arange(len(paths))
    tr_i, te_i = train_test_split(idx, test_size=TEST_FRACTION, random_state=RANDOM_STATE)

    paths_tr = [paths[i] for i in tr_i]
    paths_te = [paths[i] for i in te_i]
    texts_tr = [texts[i] for i in tr_i]
    texts_te = [texts[i] for i in te_i]

    # Per-split max length — no cross-contamination of padding sizes
    max_len_tr = max(len(t) for t in texts_tr)
    max_len_te = max(len(t) for t in texts_te)
    y_tr, lens_tr = encode_targets_padded(texts_tr, char_to_i, max_len_tr)
    y_te, lens_te = encode_targets_padded(texts_te, char_to_i, max_len_te)

    print(
        f"samples: {len(paths)}  |  vocab (incl. blank): {n_classes}  |  "
        f"max label len  train={max_len_tr}  test={max_len_te}  |  "
        f"CTC_TIME_STEPS={CTC_TIME_STEPS}"
    )

    # Sanity-check CTC constraint: T >= 2L - 1 for every sample
    worst = max(2 * lens_tr.max() - 1, 2 * lens_te.max() - 1)
    assert CTC_TIME_STEPS >= worst, (
        f"CTC_TIME_STEPS={CTC_TIME_STEPS} < {worst} (2*max_label_len - 1). "
        "Raise CTC_TIME_STEPS or lower MAX_SEQ_LEN."
    )

    # ------------------------------------------------------------------
    # 3. Load images
    # ------------------------------------------------------------------
    print("Loading train images…")
    X_tr = build_images(paths_tr)
    print("Loading test images…")
    X_te = build_images(paths_te)

    X_tr_t   = torch.from_numpy(X_tr)
    X_te_t   = torch.from_numpy(X_te)
    y_tr_t   = torch.from_numpy(y_tr)
    y_te_t   = torch.from_numpy(y_te)
    lens_tr_t = torch.from_numpy(lens_tr)
    lens_te_t = torch.from_numpy(lens_te)

    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t, lens_tr_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    # ------------------------------------------------------------------
    # 4. Model, optimizer, loss
    # ------------------------------------------------------------------
    model = WordCRNN(n_classes).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # LR schedule: halve LR if train CTC hasn't improved for 10 eval windows
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    # ------------------------------------------------------------------
    # 5. Training loop
    # ------------------------------------------------------------------
    loss_steps:     list[int]   = []
    loss_vals:      list[float] = []
    acc_steps:      list[int]   = []
    train_seq_hist: list[float] = []
    test_seq_hist:  list[float] = []
    train_cer_hist: list[float] = []
    test_cer_hist:  list[float] = []

    last_seq_acc = last_mean_cer = last_test_ctc = 0.0
    global_step  = 0

    model.train()
    pbar = tqdm(total=NUM_EPOCHS * len(loader), desc="train", unit="step")

    for epoch in range(NUM_EPOCHS):
        for xb, yb, lb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            lb = lb.to(DEVICE)

            opt.zero_grad(set_to_none=True)
            logp = model(xb)
            tlen, bsz, _ = logp.shape
            il   = torch.full((bsz,), tlen, dtype=torch.long, device=DEVICE)
            loss = ctc(logp, ctc_targets_flat(yb, lb), il, lb)
            loss.backward()

            # Gradient clipping — prevents LSTM exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            opt.step()
            global_step += 1

            loss_steps.append(global_step)
            loss_vals.append(float(loss.item()))
            pbar.set_postfix(
                epoch=f"{epoch + 1}/{NUM_EPOCHS}",
                loss=f"{loss.item():.4f}",
            )
            pbar.update(1)

            # ----------------------------------------------------------
            # Periodic evaluation
            # ----------------------------------------------------------
            if global_step % TEST_EVERY == 0:
                tr_lp, tr_ctc   = eval_forward_ctc(model, X_tr_t, y_tr_t, lens_tr_t, ctc)
                tr_seq, tr_cer  = sequence_metrics_from_ctc(tr_lp, texts_tr, char_list)
                te_lp, test_ctc = eval_forward_ctc(model, X_te_t, y_te_t, lens_te_t, ctc)
                seq_acc, mean_cer = sequence_metrics_from_ctc(te_lp, texts_te, char_list)

                scheduler.step(tr_ctc)   # reduce LR on training CTC plateau

                acc_steps.append(global_step)
                train_seq_hist.append(tr_seq)
                test_seq_hist.append(seq_acc)
                train_cer_hist.append(tr_cer)
                test_cer_hist.append(mean_cer)
                last_seq_acc, last_mean_cer, last_test_ctc = seq_acc, mean_cer, test_ctc

                log_line = (
                    f"[step {global_step:>6}]  "
                    f"train  ctc={tr_ctc:.4f}  seq={tr_seq:.4f}  cer={tr_cer:.4f}  |  "
                    f"test   ctc={test_ctc:.4f}  seq={seq_acc:.4f}  cer={mean_cer:.4f}"
                )
                pbar.write(log_line)
                append_eval_log(log_line, TEST_LOG_PATH)
                save_eval_visualization(
                    model,
                    X_te_t[0:1],
                    f"test[0]: {texts_te[0]}",
                    TEST_VIZ_DIR / f"step_{global_step:06d}.png",
                )
                pbar.set_postfix(
                    epoch=f"{epoch + 1}/{NUM_EPOCHS}",
                    loss=f"{loss.item():.4f}",
                    test_seq=f"{seq_acc:.3f}",
                    test_cer=f"{mean_cer:.3f}",
                )

    pbar.close()

    # ------------------------------------------------------------------
    # 6. Final evaluation & curves
    # ------------------------------------------------------------------
    tr_lp, tr_ctc     = eval_forward_ctc(model, X_tr_t, y_tr_t, lens_tr_t, ctc)
    tr_seq, tr_cer    = sequence_metrics_from_ctc(tr_lp, texts_tr, char_list)
    te_lp, test_ctc   = eval_forward_ctc(model, X_te_t, y_te_t, lens_te_t, ctc)
    seq_acc, mean_cer = sequence_metrics_from_ctc(te_lp, texts_te, char_list)

    acc_steps.append(global_step)
    train_seq_hist.append(tr_seq)
    test_seq_hist.append(seq_acc)
    train_cer_hist.append(tr_cer)
    test_cer_hist.append(mean_cer)

    log_line = (
        f"[step {global_step:>6}]  (final)  "
        f"train  ctc={tr_ctc:.4f}  seq={tr_seq:.4f}  cer={tr_cer:.4f}  |  "
        f"test   ctc={test_ctc:.4f}  seq={seq_acc:.4f}  cer={mean_cer:.4f}"
    )
    append_eval_log(log_line, TEST_LOG_PATH)
    save_eval_visualization(
        model,
        X_te_t[0:1],
        f"test[0]: {texts_te[0]}",
        TEST_VIZ_DIR / f"step_{global_step:06d}_final.png",
    )

    save_training_curves(
        loss_steps, loss_vals,
        acc_steps,
        train_seq_hist, test_seq_hist,
        train_cer_hist, test_cer_hist,
        CURVES_PATH,
    )

    print()
    print("=" * 55)
    print(f"  Final test CTC loss (mean/sample) : {test_ctc:.5f}")
    print(f"  Exact sequence accuracy           : {seq_acc:.4f}")
    print(f"  Mean CER (edit dist / |ref|)      : {mean_cer:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()