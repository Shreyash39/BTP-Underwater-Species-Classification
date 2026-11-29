"""Regression tests for the frame-edge box overlap and ROAD noise placement."""

import unittest
from pathlib import Path

import numpy as np

from maxboxacc_v2 import clip_polygon
from model_io import load_project_module


class RotatedBoxTests(unittest.TestCase):
    def test_boxes_clipped_at_a_shared_frame_edge(self):
        # Saved pilot image 8, original CAM, heat threshold 0.50.
        candidate = np.array([[-10.446149, 178.569214], [3.123080, 70.015373],
                              [235.369232, 99.046143], [221.800003, 207.599976]])
        reference = np.array([[88.385605, -6.585330], [199.253235, 129.191071],
                              [96.040924, 213.468628], [-14.826700, 77.692230]])
        frame = np.array([[0, 0], [224, 0], [224, 224], [0, 224]])
        candidate, candidate_area = clip_polygon(candidate, frame)
        reference, reference_area = clip_polygon(reference, frame)
        for boundary in (reference, reference[::-1]):
            _, intersection = clip_polygon(candidate, boundary)
            iou = intersection / (candidate_area + reference_area - intersection)
            self.assertAlmostEqual(iou, 0.4645, delta=0.0002)
            self.assertLess(iou, 0.50)

    def test_touching_boxes_have_zero_area_in_common(self):
        first = np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
        second = first + [2, 0]
        _, area = clip_polygon(first, second)
        self.assertEqual(area, 0)


class RoadTests(unittest.TestCase):
    def test_noise_is_added_to_the_imputed_values(self):
        project = Path(__file__).resolve().parent.parent
        road = load_project_module(project, "road_drop_experiment")
        image = np.zeros((3, 10, 12), dtype=np.float32)
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:9, 3:11] = True
        scale, seed = 0.01, 42
        expected = scale * np.random.default_rng(seed).standard_normal((mask.sum(), 3))
        out = road.noisy_linear_impute(image, mask, noise=scale, rng=np.random.default_rng(seed))
        np.testing.assert_allclose(out[:, mask].T, expected, rtol=1e-6, atol=1e-8)
        np.testing.assert_array_equal(out[:, ~mask], image[:, ~mask])


if __name__ == "__main__":
    unittest.main()
