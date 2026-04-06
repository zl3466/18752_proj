"""Plot train loss, train / test sequence accuracy from MLP, HOG+RNN, and CNN+RNN log.txt files."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

LEGEND_ORDER = ("MLP", "HOG+RNN", "CRNN")
LEGEND_LABELS = {"MLP": "HOG+MLP", "HOG+RNN": "HOG+RNN", "CRNN": "CNN+RNN"}

_CRNN_LINE = re.compile(
    r"\[step\s+(\d+)\]\s*(?:\(final\)\s+)?"
    r"train\s+ctc=([\d.]+)\s+seq=([\d.]+)\s+cer=([\d.]+)\s+\|\s+"
    r"test\s+ctc=([\d.]+)\s+seq=([\d.]+)\s+cer=([\d.]+)"
)
_MLP_LINE = re.compile(
    r"\[step\s+(\d+)\]\s*(?:\(final\)\s+)?"
    r"train\s+loss=([\d.]+)\s+seq=([\d.]+)\s+char=([\d.]+)\s+\|\s+"
    r"test\s+loss=([\d.]+)\s+seq=([\d.]+)\s+char=([\d.]+)\s+nmse=([\d.]+)\s*$"
)


def parse_strict(
    path: Path,
    text: str,
    pattern: re.Pattern[str],
    row: Callable[[re.Match[str]], tuple[int, tuple[float, ...]]],
) -> dict[int, tuple[float, ...]]:
    out: dict[int, tuple[float, ...]] = {}
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        m = pattern.match(s)
        if not m:
            raise SystemExit(f"{path}:{i}: bad line {s!r}")
        step, tup = row(m)
        out[step] = tup
    if not out:
        raise SystemExit(f"{path}: no non-empty lines")
    return out


def _crnn_row(m: re.Match[str]) -> tuple[int, tuple[float, float, float]]:
    return int(m.group(1)), (
        float(m.group(2)),
        float(m.group(3)),
        float(m.group(6)),
    )


def _mlp_row(m: re.Match[str]) -> tuple[int, tuple[float, float, float, float]]:
    return int(m.group(1)), (
        float(m.group(2)),
        float(m.group(3)),
        float(m.group(6)),
        float(m.group(4)),
    )


def series_ctc(d: dict[int, tuple[float, float, float]]) -> tuple[list[int], ...]:
    steps = sorted(d)
    return (
        steps,
        [d[s][0] for s in steps],
        [d[s][1] for s in steps],
        [d[s][2] for s in steps],
    )


def load_log(
    series: dict[str, tuple[list[int], list[float], list[float], list[float]]],
    key: str,
    path: Path,
    pattern: re.Pattern[str],
    row: Callable[[re.Match[str]], tuple[int, tuple[float, ...]]],
    as_series: Callable[[dict], tuple[list[int], list[float], list[float], list[float]]],
) -> None:
    if not path.is_file():
        print(f"skip {key} (missing): {path}")
        return
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SystemExit(f"{path}: empty")
    d = parse_strict(path, text, pattern, row)
    series[key] = as_series(d)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mlp", type=Path, default=HERE / "test_mlp" / "log.txt")
    p.add_argument("--hog", type=Path, default=HERE / "test_hog" / "log.txt")
    p.add_argument("--crnn", type=Path, default=HERE / "test" / "log.txt")
    p.add_argument("-o", "--out", type=Path, default=HERE / "compare_training_logs.png")
    args = p.parse_args()

    series: dict[str, tuple[list[int], list[float], list[float], list[float]]] = {}

    load_log(series, "CRNN", args.crnn, _CRNN_LINE, _crnn_row, series_ctc)
    load_log(series, "HOG+RNN", args.hog, _CRNN_LINE, _crnn_row, series_ctc)

    def mlp_as_series(d: dict[int, tuple[float, ...]]) -> tuple[list[int], ...]:
        steps = sorted(d)
        return (
            steps,
            [d[s][0] for s in steps],
            [d[s][1] for s in steps],
            [d[s][2] for s in steps],
        )

    load_log(series, "MLP", args.mlp, _MLP_LINE, _mlp_row, mlp_as_series)

    if not series:
        raise SystemExit("No log files to plot (all paths missing).")

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    panels = [
        (axes[0], "Train loss", "loss", 1),
        (axes[1], "Train Accuracy", "train seq acc", 2),
        (axes[2], "Test Accuracy", "test seq acc", 3),
    ]
    for ax, title, ylab, col in panels:
        for name in LEGEND_ORDER:
            if name not in series:
                continue
            t = series[name]
            ax.plot(t[0], t[col], label=LEGEND_LABELS[name], lw=1.2)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        if col > 1:
            ax.set_ylim(0, 1.05)
    axes[2].set_xlabel("global step")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
