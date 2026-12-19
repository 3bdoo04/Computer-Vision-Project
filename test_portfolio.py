"""Run from the repository root with python -m unittest -v."""

import csv
import importlib.util
import json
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

    def test_grading_and_item_analysis(self):
        demo(5)
        project = folder(5)
        expected = json.loads((project / "images/expected.json").read_text())
        key = (project / "key.txt").read_text().strip()
        with (project / "output/scores.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 12)
        for row, name in zip(rows, sorted(expected)):
            answers = expected[name]
            self.assertEqual([row[f"Q{i}"] for i in range(1, 11)], answers)
            self.assertEqual(int(row["review"]), answers.count("review"))
            self.assertEqual(
                int(row["score"]), sum(a == b for a, b in zip(answers, key))
            )
        with (project / "output/items.csv").open() as file:
            items = list(csv.DictReader(file))
        self.assertEqual(len(items), 10)
        for i, row in enumerate(items):
            fraction = np.mean([a[i] == key[i] for a in expected.values()])
            self.assertAlmostEqual(float(row["facility"]), fraction, places=4)

    def test_blank_and_invalid_forms(self):
        grader = module(5, "grader")
        template = image(5, "images/template.png")
        answers, _ = grader.grade(template, "ABCDABCDAB")
        self.assertEqual(answers, ["blank"] * 10)
        with self.assertRaises(ValueError):
            grader.grade(template, "A")
        template[:70, :70] = 255
        with self.assertRaises(ValueError):
            grader.grade(template, "ABCDABCDAB")

    def test_board_localization(self):
        demo(19)
        project = folder(19)
        truth = json.loads((project / "images/faults.json").read_text())
        found = json.loads((project / "output/regions.json").read_text())
        self.assertEqual(len(found), len(truth))
        for (x, y, w, h), (a, b, c, d) in zip(sorted(truth), sorted(found)):
            intersection = max(0, min(x + w, a + c) - max(x, a)) * max(
                0, min(y + h, b + d) - max(y, b)
            )
            self.assertGreater(intersection / (w * h + c * d - intersection), 0.8)

    def test_board_control(self):
        inspector = module(19, "inspection")
        reference = image(19, "images/reference.png")
        _, _, regions, _ = inspector.inspect(reference, image(19, "images/control.jpg"))
        self.assertEqual(regions, [])
        with self.assertRaises(ValueError):
            inspector.inspect(reference, np.zeros_like(reference))

    def test_focus_reconstruction(self):
        demo(20)
        stack = module(20, "stack")
        images = [image(20, f"images/focus{i}.png") for i in (1, 2, 3)]
        frames, offsets = stack.align(images)
        np.testing.assert_allclose(offsets, [[-3, 2], [0, 0], [3, -2]], atol=0.25)
        ref = image(20, "images/reference.png")
        result = image(20, "output/stack.png")
        score = cv.PSNR(ref[6:-6, 6:-6], result[6:-6, 6:-6])
        best = max(cv.PSNR(ref[6:-6, 6:-6], im[6:-6, 6:-6]) for im in frames)
        self.assertGreater(score, best + 10)

    def test_focus_input_validation(self):
        stack = module(20, "stack")
        im = image(20, "images/focus1.png")[:231, :307]
        with self.assertRaises(ValueError):
            stack.align([im])
        with self.assertRaises(ValueError):
            stack.align([im, im[:-1]])
        result, _ = stack.fuse([im, im])
        np.testing.assert_allclose(result, im, atol=1)
