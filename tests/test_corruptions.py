import numpy as np
import pytest

from adaptedge.corruptions import (CONDITIONS, HELDOUT, PROFILE_CONDITIONS, apply_condition, clahe_lab,
                                   quality_features, to_tensor)


def _img(seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((512, 512, 3), np.uint8)
    base[::8] = 200
    base[:, ::16] = 90
    return np.clip(base + rng.integers(0, 40, base.shape), 0, 255).astype(np.uint8)


def test_condition_names():
    assert len(PROFILE_CONDITIONS) == 13 and len(CONDITIONS) == 15
    assert set(HELDOUT) == {"blur2_dark40", "noise30_jpeg40"}
    with pytest.raises(KeyError):
        apply_condition(_img(), "x", "fog99")


@pytest.mark.parametrize("cond", list(CONDITIONS))
def test_reproducible_range_shape(cond):
    img = _img()
    a = apply_condition(img, "pcb1_normal_0001", cond)
    b = apply_condition(img.copy(), "pcb1_normal_0001", cond)
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b), "same image id + condition must give identical pixels"
    assert a.min() >= 0 and a.max() <= 255
    if cond == "clean":
        assert np.array_equal(a, img)


def test_noise_seed_depends_on_image_id():
    img = _img()
    a = apply_condition(img, "id_a", "noise15")
    b = apply_condition(img, "id_b", "noise15")
    assert not np.array_equal(a, b)


def test_quality_features_respond_to_disturbances():
    img = _img()
    q0 = quality_features(img)
    assert quality_features(apply_condition(img, "i", "dark40"))["brightness"] < q0["brightness"] * 0.5
    assert quality_features(apply_condition(img, "i", "blur3"))["blur_score"] < q0["blur_score"]
    assert quality_features(apply_condition(img, "i", "noise30"))["noise_proxy"] > q0["noise_proxy"]


def test_preprocess_shapes():
    img = _img()
    assert to_tensor(img, 224).shape == (1, 3, 224, 224)
    assert to_tensor(img, 384).dtype == np.float32
    assert clahe_lab(apply_condition(img, "i", "dark40")).shape == img.shape
