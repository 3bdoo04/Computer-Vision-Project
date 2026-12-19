"""Run from the repository root with python -m unittest -v."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from portfolio.geometry import rectify

ROOT = Path(__file__).resolve().parent


def folder(number):
    return next(ROOT.glob(f"Project{number} - *"))


def module(number, name):
    spec = importlib.util.spec_from_file_location(name, folder(number) / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def demo(number):
    run = subprocess.run(
        [sys.executable, "main.py"],
        cwd=folder(number),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    result = cv.imread(str(folder(number) / "output/demo.jpg"))
    if result is None or result.std() < 10:
        raise AssertionError("Empty result panel")
    return run.stdout


def image(number, name):
    return cv.imread(str(folder(number) / name))


class PortfolioTests(unittest.TestCase):
    def test_scanner(self):
        demo(1)
        scan = image(1, "output/scan.png")
        self.assertEqual(set(np.unique(scan)), {0, 255})
        self.assertTrue(0.03 < np.mean(scan == 0) < 0.15)

    def test_page_localization(self):
        # Vary pose and illumination independently on procedurally drawn pages.
        rng = np.random.default_rng(381)
        page = np.full((320, 240, 3), 240, np.uint8)
        page[50:280:17, 25:215] = 45
        for _ in range(36):
            target = np.float32(
                [[105, 55], [365, 55], [365, 375], [105, 375]]
            ) + rng.integers(-35, 36, (4, 2)).astype(np.float32)
            H = cv.getPerspectiveTransform(
                np.float32([[0, 0], [239, 0], [239, 319], [0, 319]]), target
            )
            scene = cv.warpPerspective(page, H, (470, 430), borderValue=(35, 35, 35))
            gradient = np.linspace(rng.uniform(0.48, 0.92), 1, 470)[None, :, None]
            _, found = rectify(np.uint8(scene * gradient))
            self.assertLess(np.linalg.norm(found - target, axis=1).max(), 6)
        with self.assertRaises(ValueError):
            rectify(np.zeros_like(page))

    def test_panorama(self):
        demo(3)
        result = image(3, "output/panorama.jpg")
        self.assertAlmostEqual(result.shape[1], 1980, delta=5)
        self.assertAlmostEqual(result.shape[0], 740, delta=5)
        self.assertLess(np.mean(result.max(axis=2) == 0), 0.02)

    def test_coins(self):
        self.assertIn("EGP 3.25", demo(4))
        coins = module(4, "coins")
        im = image(4, "images/coins.png")
        found, scale = coins.count(im, 30)
        self.assertEqual(sorted(row[-1] for row in found), [25, 50, 50, 100, 100])
        self.assertAlmostEqual(scale, 8)
        with self.assertRaises(ValueError):
            coins.count(np.zeros_like(im), 30)

    def test_tag(self):
        demo(9)
        enhance = module(9, "enhance")
        clean = image(9, "output/tag.png")
        self.assertLess(enhance.spread(clean), 10)
        self.assertGreater(clean.std(), 40)

    def test_hdr(self):
        demo(10)
        fusion = module(10, "fusion")
        out = image(10, "output/mapped.png")
        self.assertLess(fusion.clipped(out), 0.01)
        levels = np.float32([0.01, 0.4, 2])
        offsets = [-3, 0, 3]
        frames = [
            np.uint8(255 * np.minimum(levels * 2**e, 1) ** (1 / 2.2) + 0.5).reshape(
                1, 1, 3
            )
            for e in offsets
        ]
        np.testing.assert_allclose(
            fusion.merge(frames, offsets).ravel(), levels, rtol=0.025
        )
        with self.assertRaises(ValueError):
            fusion.merge(frames, [0, 0, 1])

    def test_isp(self):
        demo(11)
        isp = module(11, "isp")
        raw = np.zeros((16, 16), np.uint16)
        raw[::2, ::2] = 65535
        rgb = isp.stages(raw)["Gamma"]
        self.assertEqual(rgb[8, 8].tolist(), [255, 0, 0])
        with self.assertRaises(ValueError):
            isp.stages(rgb)

    def test_leaves(self):
        output = demo(13)
        for name in ["Early_blight", "Late_blight", "healthy"]:
            self.assertIn(f"{name}.png -> {name}", output)

    def test_ocr(self):
        output = demo(14)
        self.assertIn("beh.png -> beh", output)
        self.assertIn("alef.png -> alef", output)
        segment = module(14, "dataset").segment
        with self.assertRaises(ValueError):
            segment(np.zeros((32, 32, 3), np.uint8))

    def test_screening(self):
        output = demo(18)
        self.assertIn("Normal2.png -> Normal", output)
        self.assertIn("Pneumonia.png -> Pneumonia", output)
