"""Frozen ImageNet MobileNetV2 + logistic classification head."""

import argparse
import hashlib
import time
import urllib.request
from pathlib import Path

import cv2 as cv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from portfolio.display import panel, read


def download(name, url, digest):
    path = Path(".cache") / name
    path.parent.mkdir(exist_ok=True)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {name} at {url}")
            path.write_bytes(data)
            return path
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def backbone():
    path = download(
        "model.onnx",
        "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx",
        "c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f",
    )
    cv.setNumThreads(4)
    return cv.dnn.readNet(str(path))


def features(net, images, size):
    batches = []
    for start in range(0, len(images), 32):
        batch = cv.dnn.blobFromImages(
            list(images[start : start + 32]), 1 / 255, (size, size), swapRB=True
        )
        batch -= np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        batch /= np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
        net.setInput(batch)
        # Pool over both spatial axes so smaller inputs also produce 1280 features.
        batches.append(
            net.forward("onnx_node!mobilenetv20_features_relu1_fwd").mean((2, 3))
        )
    return np.concatenate(batches)


def predict(x, head):
    scores = x @ head["weights"].T + head["bias"]
    if scores.shape[1] == 1:
        return (scores[:, 0] > 0).astype(int)
    return scores.argmax(1)


def train(net, train_set, test_set, names, size, baseline=None):
    images, y = train_set
    test, truth = test_set
    print(f"Train {len(y)}, test {len(truth)}", flush=True)
    x = features(net, images, size)
    xt = features(net, test, size)
    with threadpool_limits(limits=1):
        model = LogisticRegression(class_weight="balanced", max_iter=1500, C=0.1).fit(
            x, y
        )
    head = {"weights": model.coef_, "bias": model.intercept_}
    pred = predict(xt, head)
    assert np.array_equal(pred, model.predict(xt))
    np.savez_compressed("head.npz", **head)
    matrix = confusion_matrix(truth, pred)
    accuracy = np.mean(pred == truth)
    report = f"Train {len(y)} | test {len(truth)} | accuracy {accuracy:.2%}\nRows = actual, columns = predicted\n{matrix}\n"
    report += classification_report(
        truth, pred, target_names=names, digits=4, zero_division=0
    )
    if baseline:
        score = baseline(images, y, test, truth)
        report += f"Color/texture kNN {score:.2%}, CNN minus baseline {100*(accuracy-score):+.2f} percentage points\n"
    Path("results.txt").write_text(report)
    print(report)
    return truth, pred, matrix


def run(title, names, size, load, prepare=lambda image: image, baseline=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Download data, fit head and rewrite evaluation report",
    )
    parser.add_argument("images", nargs="*", default=[])
    args = parser.parse_args()
    demo = not args.images
    if demo:
        args.images = sorted(Path("images").glob("*.png"))
    net = backbone()
    if args.train:
        train(net, *load(), names, size, baseline)
    images = [prepare(read(p)) for p in args.images]
    with np.load("head.npz") as head:
        predictions = predict(features(net, images, size), head)
    for p, i in zip(args.images, predictions):
        print(f"{p} -> {names[i]}")
    items = []
    for path, im, i in zip(args.images, images, predictions):
        truth = Path(path).stem.rstrip("0123456789")
        caption = f"{truth} -> {names[i]}" if demo else "Predicted " + names[i]
        items.append((caption, im))
    panel(
        title,
        Path("results.txt").read_text().splitlines()[0] + " (test split)",
        items,
        min(3, len(items)),
        height=300,
    )
