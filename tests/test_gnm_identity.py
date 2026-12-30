"""Check the single-image fit against the pinned Google GMR camera signature."""
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.detectors import iterative_detector


def main(binary, source, pack):
    image = cv2.cvtColor(cv2.imread(source), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    args = [binary, "gnm-fit", pack, str(w), str(h)]
    payload = subprocess.check_output(args, input=image.tobytes())
    assert payload[:4] == b"GNP1" and len(payload) == 4 + 4 * 651
    for bad in (image.tobytes()[:-1], image.tobytes() * 2):
        result = subprocess.run(args, input=bad, capture_output=True)
        assert result.returncode != 0 and not result.stdout
    fit = np.frombuffer(payload, "<f4", count=651, offset=4)
    weights = Path(pack) / "tflite"
    glr = landmarks.LandmarkModel.from_custom_dir(str(weights / "glr_head_small"))
    box, = iterative_detector.IterativeDetector(model=glr).predict_from_image(image)
    reg = gmr.GMRModel.from_custom_dir(str(weights / "gmr_head"), signature="inference_with_camera_to_image")
    roi = reg.roi_from_box(box)
    intrinsic = camera.PinholeIntrinsics.from_image_sizes([(w, h)]).crop([roi])
    result = reg.predict_from_rois([image], [roi], camera_to_image=intrinsic)
    for name, actual, ref in (("identity", fit[:253], result.identity[0]),
                              ("translation", fit[253:256], result.translation[0])):
        print(name, "peak error", abs(actual - ref).max())
        np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=0)


if __name__ == "__main__":
    main(*sys.argv[1:])
