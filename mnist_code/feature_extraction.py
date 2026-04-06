import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from skimage.feature import hog

DATA = Path("/home/zl3466/Documents/cmu/18749/proj/data/minst")
VIZ = Path(f"{DATA}/feature_viz")
HOG_KW = dict(orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2))


def load_mnist_ubyte(images_path, labels_path):
    with open(images_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"bad magic {magic}")
        buf = f.read()
    X = np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols).astype(np.float64)
    with open(labels_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"bad magic {magic}")
        y = np.frombuffer(f.read(), dtype=np.uint8).copy()
    return X, y


def hog_features(X):
    # MNIST is 28x28; 7 divides 28 so cells tile evenly (4x4 grid).
    # orientations=9, cells_per_block=(2,2) are common HOG defaults (not tuned here).
    out = []
    for img in X:
        h = hog(img, **HOG_KW, feature_vector=True)
        out.append(h)
    return np.stack(out, axis=0)


def pca_raw_pixels(X_train, X_test, n_components=50):
    # Default 50: moderate compression from 784-D; tune via variance explained or validation.
    tr = X_train.reshape(X_train.shape[0], -1)
    te = X_test.reshape(X_test.shape[0], -1)
    pca = PCA(n_components=n_components)
    return pca.fit_transform(tr), pca.transform(te), pca


def lda_raw_pixels(X_train, y_train, X_test, n_components=9):
    # 10 MNIST classes -> at most 9 discriminants (n_classes - 1).
    tr = X_train.reshape(X_train.shape[0], -1)
    te = X_test.reshape(X_test.shape[0], -1)
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    return lda.fit_transform(tr, y_train), lda.transform(te), lda


def visualize_features(X_tr, X_te, hog_tr, hog_te, pca_tr, pca_te, lda_tr, lda_te):
    """Same vectors used for training: pixels (28×28) | HOG | PCA | LDA as 1×D heatmaps."""
    VIZ.mkdir(parents=True, exist_ok=True)
    imgs = list(X_tr) + list(X_te)
    hogs = list(hog_tr) + list(hog_te)
    pcas = list(pca_tr) + list(pca_te)
    ldas = list(lda_tr) + list(lda_te)
    k_tr, k_te = X_tr.shape[0], X_te.shape[0]
    tags = [f"train {i}" for i in range(k_tr)] + [f"test {i}" for i in range(k_te)]
    n = len(imgs)
    fig, ax = plt.subplots(n, 4, figsize=(10, 2.2 * n))
    if n == 1:
        ax = ax.reshape(1, -1)
    col_names = ("raw (flatten→784)", "HOG feats", "PCA feats", "LDA feats")
    for r in range(n):
        ax[r, 0].imshow(imgs[r], cmap="gray", vmin=0, vmax=255)
        ax[r, 0].set_ylabel(tags[r], fontsize=8)
        ax[r, 1].imshow(hogs[r][np.newaxis, :], cmap="viridis", aspect="auto")
        ax[r, 2].imshow(pcas[r][np.newaxis, :], cmap="viridis", aspect="auto")
        ax[r, 3].imshow(ldas[r][np.newaxis, :], cmap="coolwarm", aspect="auto")
        for c in range(4):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
        if r == 0:
            for c, name in enumerate(col_names):
                ax[0, c].set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(VIZ / "features_train.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    N_TRAIN = 1000
    N_TEST = 500

    X_tr, y_tr = load_mnist_ubyte(DATA / "train-images.idx3-ubyte", DATA / "train-labels.idx1-ubyte")
    X_te, y_te = load_mnist_ubyte(DATA / "t10k-images.idx3-ubyte", DATA / "t10k-labels.idx1-ubyte")
    X_tr = X_tr[:N_TRAIN]
    y_tr = y_tr[:N_TRAIN]
    X_te = X_te[:N_TEST]
    y_te = y_te[:N_TEST]

    X_tr_h = hog_features(X_tr)
    X_te_h = hog_features(X_te)
    X_tr_p, X_te_p, _ = pca_raw_pixels(X_tr, X_te, n_components=50)
    X_tr_l, X_te_l, _ = lda_raw_pixels(X_tr, y_tr, X_te, n_components=9)
    print("HOG:", X_tr_h.shape, X_te_h.shape)
    print("PCA:", X_tr_p.shape, X_te_p.shape)
    print("LDA:", X_tr_l.shape, X_te_l.shape)
    visualize_features(
        X_tr[:2],
        X_te[:2],
        X_tr_h[:2],
        X_te_h[:2],
        X_tr_p[:2],
        X_te_p[:2],
        X_tr_l[:2],
        X_te_l[:2],
    )
    print("figures ->", VIZ)
