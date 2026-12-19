"""Tests for the fixed tilt of the validation pictures and the wider random rotation of training (augment.py, data.py,
train.py)."""
from pathlib import Path

import numpy
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import augment  # noqa: E402
import data  # noqa: E402
import train  # noqa: E402
from PIL import Image  # noqa: E402

SPEC = Path(__file__).resolve().parent.parent / "specs" / "exp-001_first-experiment.toml"


def _bar():
    """Returns a 28 by 28 grey picture with one white vertical bar in the middle."""
    picture = numpy.zeros((28, 28), dtype=numpy.uint8)
    picture[4:24, 13:15] = 255
    return Image.fromarray(picture)


def test_the_tilt_angle_is_fixed_for_each_picture_and_stays_within_the_limit():
    angles = [augment.tilt_angle(number, 45.0) for number in range(500)]
    assert angles == [augment.tilt_angle(number, 45.0) for number in range(500)]
    assert all(-45.0 <= angle <= 45.0 for angle in angles)
    assert len(set(angles)) > 400 and min(angles) < -40 and max(angles) > 40
    assert augment.tilt_angle(7, 0.0) == 0.0


def test_a_tilt_of_zero_leaves_the_picture_unchanged_and_a_tilt_turns_it():
    bar = _bar()
    assert numpy.array_equal(numpy.asarray(augment.tilt_picture(bar, 0.0)), numpy.asarray(bar))
    turned = augment.tilt_picture(bar, 90.0)
    assert turned.size == (28, 28) and turned.mode == "L"
    # A vertical bar turned by 90 degrees lies across the middle row
    assert numpy.asarray(turned)[14, 6:22].min() > 200 and numpy.asarray(turned)[4, 14] < 50


def test_the_training_rotation_takes_its_limit_from_the_setting():
    rotation = augment.build_transform(True, degrees=45.0).transforms[0]
    assert list(rotation.degrees) == [-45.0, 45.0]
    assert list(augment.build_transform(True).transforms[0].degrees) == [-10.0, 10.0]


class _Pictures:
    """A stand-in for torchvision's MNIST without a transform: (picture, digit) for each number."""

    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, number):
        return _bar(), number % 10


def test_tilted_images_turn_each_picture_by_the_angle_of_its_number_and_keep_its_digit():
    tilted = data.TiltedImages(_Pictures(5), 45.0)
    assert len(tilted) == 5
    tensor, digit = tilted[3]
    expected = augment.build_transform(False)(augment.tilt_picture(_bar(), augment.tilt_angle(3, 45.0)))
    assert digit == 3 and torch.equal(tensor, expected)


def test_the_settings_file_sets_the_validation_tilt_and_the_training_rotation(tmp_path):
    text = SPEC.read_text(encoding="utf-8").replace("[train]\n", "[train]\nval_tilt = 45.0\naugment_degrees = 30.0\n", 1)
    spec = tmp_path / "spec.toml"
    spec.write_text(text, encoding="utf-8")
    args = train.parse_args(["--spec", str(spec)])
    assert args.val_tilt == 45.0 and args.augment_degrees == 30.0
    plain = train.parse_args(["--spec", str(SPEC)])
    assert plain.val_tilt == 0.0 and plain.augment_degrees == 10.0
