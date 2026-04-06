"""MNIST digit classification: compare HOG, PCA, and LDA features with four classifiers."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from feature_extraction import (
    DATA,
    hog_features,
    lda_raw_pixels,
    load_mnist_ubyte,
    pca_raw_pixels,
)

N_TRAIN = 15000
N_TEST = 2500
N_PCA = 50
N_LDA = 9


def one_hot(y, n_classes):
    return np.eye(n_classes, dtype=np.float64)[y]


def prob_mse_metrics(y_true, proba):
    """MSE(one-hot y, p); normalized MSE = MSE / σ²_y with σ²_y = Var(y) over all one-hot entries."""
    n_classes = proba.shape[1]
    y_oh = one_hot(y_true, n_classes)
    mse = mean_squared_error(y_oh, proba)
    sigma2_y = np.var(y_oh)
    nmse = mse / sigma2_y
    return mse, nmse


def build_models():
    # Fresh instances per feature type (fit mutates estimators).
    return [
        ("logistic regression", LogisticRegression(max_iter=200, C=1.0, solver="lbfgs")),
        ("svm (rbf)", SVC(C=1.0, kernel="rbf", probability=True)),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=2000,
            random_state=0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            tol=1e-3)),
        ("gaussian naive bayes", GaussianNB()),
    ]


def run_classifiers(feature_name, X_tr, X_te, y_tr, y_te):
    # Same scaling for every representation so SVM/MLP/NB see comparable scales.
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    print(f"\n--- {feature_name}  (dim={X_tr.shape[1]}) ---\n")
    for clf_name, clf in build_models():
        # MLP can still warn at max_iter when loss wiggles above tol; early stopping usually stops earlier.
        if isinstance(clf, MLPClassifier):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(X_tr, y_tr)
        else:
            clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        acc = accuracy_score(y_te, pred)
        proba = clf.predict_proba(X_te)
        mse, nmse = prob_mse_metrics(y_te, proba)
        print(f"{clf_name}")
        print(f"  accuracy     {acc:.4f}")
        print(f"  prob. MSE    {mse:.6f}")
        print(f"  norm. MSE    {nmse:.4f}")
        print()


def main():
    X_tr, y_tr = load_mnist_ubyte(DATA / "train-images.idx3-ubyte", DATA / "train-labels.idx1-ubyte")
    X_te, y_te = load_mnist_ubyte(DATA / "t10k-images.idx3-ubyte", DATA / "t10k-labels.idx1-ubyte")
    X_tr, y_tr = X_tr[:N_TRAIN], y_tr[:N_TRAIN]
    X_te, y_te = X_te[:N_TEST], y_te[:N_TEST]

    print(f"train {N_TRAIN}  test {N_TEST}\n")

    print("HOG …")
    X_tr_h = hog_features(X_tr)
    X_te_h = hog_features(X_te)
    run_classifiers("HOG", X_tr_h, X_te_h, y_tr, y_te)

    print("PCA (raw pixels) …")
    X_tr_p, X_te_p, _ = pca_raw_pixels(X_tr, X_te, n_components=N_PCA)
    run_classifiers("PCA", X_tr_p, X_te_p, y_tr, y_te)

    print("LDA (raw pixels) …")
    X_tr_l, X_te_l, _ = lda_raw_pixels(X_tr, y_tr, X_te, n_components=N_LDA)
    run_classifiers("LDA", X_tr_l, X_te_l, y_tr, y_te)


if __name__ == "__main__":
    main()
