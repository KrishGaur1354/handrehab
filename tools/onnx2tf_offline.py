"""Run the onnx2tf CLI without its sample-image download.

onnx2tf fetches a sample .npy from GitHub for an internal shape check, and that download now fails to load
("Cannot load file containing pickled data"). This wrapper supplies our own calibration images instead.

  python tools/onnx2tf_offline.py <calib.npy> <onnx2tf arguments...>
"""
import sys

import numpy as np

calib = np.load(sys.argv[1]).astype(np.float32)

import onnx2tf.utils.common_functions as cf  # noqa: E402
from onnx2tf import onnx2tf as core  # noqa: E402


def sample(*_args, **_kwargs):
    return calib[:20]


cf.download_test_image_data = sample
core.download_test_image_data = sample
sys.argv = ["onnx2tf"] + sys.argv[2:]
core.main()
