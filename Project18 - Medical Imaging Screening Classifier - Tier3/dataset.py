"""Official PneumoniaMNIST splits from the 224-pixel Parquet mirror."""

import cv2 as cv
import numpy as np
import pyarrow.parquet as pq

from portfolio.transfer import download


def load():
    hashes = {
        "train": "57b4c58fcab0acff59c80086a139254195b1e76d5503f9b2031b0fb03dd51c5f",
        "test": "9b24ca66401c14ccf84655819e31b35faa4abc86d6320b92d72f6561f5cb1286",
    }

    def split(name):
        url = f"https://huggingface.co/datasets/danjacobellis/pneumoniamnist_224/resolve/main/data/{name}-00000-of-00001.parquet"
        table = pq.read_table(download(name + ".parquet", url, hashes[name]))
        images = [
            cv.imdecode(np.frombuffer(item.as_py()["bytes"], np.uint8), cv.IMREAD_COLOR)
            for item in table["image"]
        ]
        return images, np.asarray(table["label"].to_pylist()).ravel()

    return split("train"), split("test")
