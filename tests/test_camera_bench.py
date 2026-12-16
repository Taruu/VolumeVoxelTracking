"""Verify the live benchmark's timing boundaries without camera access."""

import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from sandbox.camera_bench import configure, decode, measure


class CameraBenchTests(unittest.TestCase):
    def test_packed_yuyv(self):
        packet = np.array([[16, 128, 235, 128]], dtype=np.uint8)
        gray = decode(packet, "YUYV", 2, 1, False)
        bgr = decode(packet, "YUYV", 2, 1, True)
        np.testing.assert_array_equal(gray, [[16, 235]])
        np.testing.assert_array_equal(bgr, [[[0, 0, 0], [255, 255, 255]]])

    def test_reject_fallback(self):
        camera = Mock()
        camera.get.return_value = cv.VideoWriter_fourcc(*"YUYV")
        with self.assertRaisesRegex(RuntimeError, "Cannot capture MJPG"):
            configure(camera, "MJPG", 1280, 720)

    def test_delivery_decode_and_color_preparation(self):
        ok, packet = cv.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
        camera = Mock()
        camera.read.return_value = ok, packet
        # Arrival, decode start, BGR ready, grayscale ready for each frame.
        ticks = [0, 1, 21, 22, 32, 33, 35, 36, 66, 67, 71, 72]
        with patch(
            "sandbox.camera_bench.perf_counter_ns", side_effect=np.array(ticks) * 1_000_000
        ):
            result = measure(camera, "MJPG", 8, 8, True, frames=2, warmup=1)
        self.assertAlmostEqual(result["measured_fps"], 1000 / 33)
        self.assertEqual(result["decode_ms"]["mean"], 3)
        self.assertEqual(result["tracker_input_ms"]["mean"], 4)
        self.assertEqual(result["decode_over_budget"], 0)
