"""Tests written from the one-page concept "Training on turned digits", not from the code.

They check what the page recommends: the turn goes the stated way about the centre of the picture, training turns a
picture by a new random angle and no longer shifts it, training and scoring both blend pixels, every run is scored on
the same pictures, loading the training data leaves the held-out test file alone, and the left/right and small/large
comparisons count the right pictures. Turning is checked against trigonometry and scipy.
"""
import ast
import builtins
import io
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy
import pytest
import torch
import torchvision
from PIL import Image
from scipy import ndimage

import augment
import data
import tilt_groups

LIMIT = 45.0
CENTRE = 13.5  # middle of a 28-pixel side, counting pixel centres from 0


def seed(number):
    random.seed(number)
    numpy.random.seed(number)
    torch.manual_seed(number)


def picture(array):
    return Image.fromarray(numpy.asarray(array, dtype=numpy.uint8))


def block(row, column):
    """A black picture with a white 2x2 mark whose middle is at (row + 0.5, column + 0.5)."""
    array = numpy.zeros((28, 28), dtype=numpy.uint8)
    array[row:row + 2, column:column + 2] = 255
    return picture(array)


def speckled(number):
    """Random grey blocks kept away from the edge, so any change of redrawing shows."""
    array = numpy.zeros((28, 28), dtype=numpy.uint8)
    array[6:22, 6:22] = numpy.random.RandomState(number).randint(0, 256, (16, 16))
    return picture(array)


def grey(tensor):
    """The network's input turned back into grey levels 0 to 255."""
    return (tensor[0].numpy() * augment.MNIST_STD + augment.MNIST_MEAN) * 255


def middle(array):
    """Brightness-weighted middle of a picture, as (row, column)."""
    array = numpy.clip(numpy.asarray(array, dtype=float), 0, None)
    rows, columns = numpy.indices(array.shape)
    return (rows * array).sum() / array.sum(), (columns * array).sum() / array.sum()


def turn_of_mark(array):
    """Degrees to the left of a mark that started straight above the centre (rows count downwards)."""
    row, column = middle(array)
    return math.degrees(math.atan2(CENTRE - column, CENTRE - row))


# ---- the worked example and the way the turn goes ----

def test_the_example_point_lands_4_left_and_6_9_above_the_centre():
    left = 8 * math.sin(math.radians(30))
    up = 8 * math.cos(math.radians(30))
    assert (left, up) == (pytest.approx(4.0), pytest.approx(6.93, abs=0.01))
    turned = augment.tilt_picture(block(5, 13), 30.0)  # mark 8 pixels straight above the centre
    row, column = middle(turned)
    assert math.hypot(row - (CENTRE - up), column - (CENTRE - left)) < 0.3


def test_a_negative_angle_turns_the_same_point_to_the_right():
    row, column = middle(augment.tilt_picture(block(5, 13), -30.0))
    assert math.hypot(row - (CENTRE - 6.93), column - (CENTRE + 4.0)) < 0.3


@pytest.mark.parametrize("angle", [-45.0, -30.0, -7.3, 4.0, 17.5, 45.0])
def test_turning_matches_scipy_blending_about_the_centre(angle):
    original = speckled(1)
    other = ndimage.rotate(numpy.asarray(original, dtype=float), angle, reshape=False, order=1)
    ours = numpy.asarray(augment.tilt_picture(original, angle), dtype=float)
    rows, columns = numpy.indices((28, 28))
    inside = numpy.hypot(rows - CENTRE, columns - CENTRE) <= 12
    assert numpy.abs(ours - other)[inside].max() <= 1.5


# ---- a turn of zero ----

def test_a_turn_of_zero_changes_nothing():
    original = speckled(2)
    assert numpy.array_equal(numpy.asarray(augment.tilt_picture(original, 0.0)), numpy.asarray(original))
    expected = (torch.from_numpy(numpy.array(original)).float()[None] / 255 - augment.MNIST_MEAN) / augment.MNIST_STD
    for transform in (augment.build_transform(), augment.build_transform(augment_train=True, degrees=0.0)):
        assert torch.allclose(transform(original), expected, atol=1e-5)
    scoring, digit = data.TiltedImages([(original, 7)], 0.0)[0]
    assert digit == 7 and torch.allclose(scoring, expected, atol=1e-5)


# ---- turning in training ----

@pytest.mark.parametrize("limit", [10.0, LIMIT])
def test_training_turns_stay_within_the_limit_go_both_ways_and_differ(limit):
    seed(3)
    transform = augment.build_transform(augment_train=True, degrees=limit)
    mark = block(5, 13)
    turns = numpy.array([turn_of_mark(grey(transform(mark))) for _ in range(600)])
    slack = 1.0  # reading an angle from a small redrawn mark is not exact
    assert numpy.abs(turns).max() <= limit + slack
    assert turns.max() > 0.85 * limit and turns.min() < -0.85 * limit
    assert 0.4 < (turns > 0).mean() < 0.6
    assert len(numpy.unique(turns.round(3))) > 100


def test_training_no_longer_moves_the_picture():
    seed(4)
    transform = augment.build_transform(augment_train=True, degrees=LIMIT)
    mark = block(13, 13)  # exactly on the centre
    for _ in range(500):
        row, column = middle(grey(transform(mark)))
        assert math.hypot(row - CENTRE, column - CENTRE) < 0.25


def test_training_keeps_an_off_centre_mark_at_its_distance_from_the_centre():
    seed(5)
    transform = augment.build_transform(augment_train=True, degrees=LIMIT)
    mark = block(5, 13)  # 8 pixels from the centre; a shift or a change of size would alter that
    for _ in range(500):
        row, column = middle(grey(transform(mark)))
        assert math.hypot(row - CENTRE, column - CENTRE) == pytest.approx(8.0, abs=0.25)


def test_training_redraws_a_turned_picture_as_scoring_does():
    """Each training version must equal the scoring redraw at some angle within the limit."""
    seed(6)
    original = speckled(6)
    transform = augment.build_transform(augment_train=True, degrees=LIMIT)

    def redraw(angle):
        return numpy.asarray(augment.tilt_picture(original, float(angle)), dtype=float)

    coarse = numpy.arange(-LIMIT, LIMIT + 0.01, 0.25)
    table = numpy.stack([redraw(angle) for angle in coarse])
    for _ in range(8):
        seen = grey(transform(original))
        best = coarse[numpy.abs(table - seen).mean(axis=(1, 2)).argmin()]
        fine = [redraw(angle) for angle in numpy.arange(best - 0.3, best + 0.3, 0.005)]
        closest = min(fine, key=lambda candidate: numpy.abs(candidate - seen).mean())
        assert numpy.abs(closest - seen).max() <= 2.5


# ---- every run is scored on identical pictures ----

def test_scoring_pictures_are_the_same_whatever_the_random_state():
    pictures = [(speckled(n), n % 10) for n in range(40)]
    seed(7)
    first = [data.TiltedImages(pictures, LIMIT)[n][0] for n in range(40)]
    seed(8)
    second_set = data.TiltedImages(pictures, LIMIT)
    second = {n: second_set[n][0] for n in reversed(range(40))}  # read in another order
    assert all(torch.equal(first[n], second[n]) for n in range(40))


def test_a_scoring_picture_is_its_fixed_turn_of_the_original():
    pictures = [(speckled(n), n % 10) for n in range(20)]
    scoring = data.TiltedImages(pictures, LIMIT)
    plain = augment.build_transform()
    for n, (original, digit) in enumerate(pictures):
        tensor, label = scoring[n]
        assert label == digit
        assert torch.equal(tensor, plain(augment.tilt_picture(original, augment.tilt_angle(n, LIMIT))))


def test_the_fixed_angles_are_the_same_in_a_fresh_process():
    numbers = [0, 1, 2, 999, 9999, 59999]
    code = f"import augment; print([augment.tilt_angle(n, {LIMIT}) for n in {numbers}])"
    for hash_seed in ("1", "2"):
        out = subprocess.run([sys.executable, "-c", code], cwd=Path(augment.__file__).parent, check=True,
                             capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": hash_seed})
        assert ast.literal_eval(out.stdout.strip().splitlines()[-1]) == [augment.tilt_angle(n, LIMIT) for n in numbers]


def test_fixed_angles_use_the_whole_range_and_about_half_go_each_way():
    angles = numpy.array([augment.tilt_angle(n, LIMIT) for n in range(5000)])
    assert numpy.abs(angles).max() <= LIMIT
    assert angles.max() > 44 and angles.min() < -44
    assert 2350 < (angles > 0).sum() < 2650  # the page: about 2,500 pictures each side


# ---- the loaders ----

class StandInDigits(torch.utils.data.Dataset):
    """Stands in for torchvision's MNIST and notes which file each request asked for."""

    asked = []

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        StandInDigits.asked.append(train)
        self.transform = transform
        count = 60000 if train else 10000
        self.data = torch.zeros(count, 28, 28, dtype=torch.uint8)
        self.data[:, 5:7, 13:15] = 255
        self.targets = torch.arange(count) % 10

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image = Image.fromarray(self.data[index].numpy())
        return (self.transform(image) if self.transform else image), int(self.targets[index])


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    StandInDigits.asked = []
    monkeypatch.setattr(torchvision.datasets, "MNIST", StandInDigits)
    monkeypatch.setattr(data, "_mnist_root", lambda *args, **kwargs: str(tmp_path))
    return str(tmp_path)


@pytest.mark.parametrize("options", [{}, {"augment_train": True, "augment_degrees": LIMIT, "val_tilt": LIMIT},
                                     {"val_tilt": LIMIT}])
def test_loading_the_training_data_does_not_read_the_test_file(stand_in, monkeypatch, options):
    real_open = builtins.open

    def guarded(file, *args, **kwargs):
        assert "t10k" not in str(file), f"the held-out test file was opened: {file}"
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    train, scored = data.load_training_data(stand_in, **options)
    train[0], scored[0]
    assert StandInDigits.asked and all(StandInDigits.asked)


def test_the_loaded_training_pictures_turn_up_to_45_degrees_anew_each_pass(stand_in):
    seed(9)
    train, _ = data.load_training_data(stand_in, augment_train=True, augment_degrees=LIMIT, val_tilt=LIMIT)
    turns = numpy.array([turn_of_mark(grey(train[0][0])) for _ in range(300)])
    assert numpy.abs(turns).max() <= LIMIT + 1.0
    assert turns.max() > 38 and turns.min() < -38
    first_three = [train[1][0] for _ in range(3)]
    assert not torch.equal(first_three[0], first_three[1]) and not torch.equal(first_three[1], first_three[2])


def test_runs_with_and_without_turning_are_scored_on_identical_pictures(stand_in):
    seed(10)
    _, baseline = data.load_training_data(stand_in, augment_train=False, val_tilt=LIMIT)
    seed(11)
    _, turned = data.load_training_data(stand_in, augment_train=True, augment_degrees=LIMIT, val_tilt=LIMIT)
    for n in range(0, 60000, 997):
        assert torch.equal(baseline[n][0], turned[n][0]) and baseline[n][1] == turned[n][1]


# ---- left against right, small against large ----

def answers(numbers, right):
    """Invented answers: picture number n is read correctly when right(n) is true."""
    rows, lookup = [], {}
    for n in numbers:
        truth = n % 10
        label = truth if right(n) else (truth + 1) % 10
        rows.append({"item": f"picture-{n}", "truth": truth, "predictions": [{"label": label, "confidence": 0.9}]})
        lookup[f"picture-{n}"] = n
    return rows, lookup


def members(numbers):
    """My own grouping from the fixed angle: left is positive, small under 15, large over 35 degrees."""
    angle = {n: augment.tilt_angle(n, LIMIT) for n in numbers}
    return {"left": [n for n in numbers if angle[n] > 0], "right": [n for n in numbers if angle[n] < 0],
            "small": [n for n in numbers if abs(angle[n]) < 15], "large": [n for n in numbers if abs(angle[n]) > 35]}


@pytest.mark.parametrize("wrong_group", ["left", "right", "small", "large"])
def test_each_group_holds_the_right_pictures_and_gaps_have_the_stated_sign(wrong_group):
    numbers = range(3000)
    groups = members(numbers)
    wrong = set(groups[wrong_group][::3])  # a known third of one group is misread
    result = tilt_groups.compare(*answers(numbers, lambda n: n not in wrong), LIMIT)
    shares = {}
    for name, held in groups.items():
        correct = sum(n not in wrong for n in held)
        found = result["groups"][name]
        assert (found["correct"], found["count"]) == (correct, len(held)), name
        shares[name] = correct / len(held)
        assert found["share"] == pytest.approx(shares[name])
        assert found["low"] - 1e-9 <= shares[name] <= found["high"] + 1e-9
    for key, first, second in (("left_minus_right", "left", "right"), ("small_minus_large", "small", "large")):
        gap = result[key]
        assert gap["gap"] == pytest.approx(shares[first] - shares[second])
        assert gap["low"] - 1e-9 <= gap["gap"] <= gap["high"] + 1e-9


def test_pictures_just_either_side_of_15_and_35_degrees_are_grouped_correctly():
    angles = numpy.array([abs(augment.tilt_angle(n, LIMIT)) for n in range(100000)])
    for limit, name, inside_is_below in ((15.0, "small", True), (35.0, "large", False)):
        below = int(numpy.where(angles < limit, angles, -1).argmax())
        above = int(numpy.where(angles > limit, angles, 99).argmin())
        assert limit - angles[below] < 0.01 and angles[above] - limit < 0.01
        for number, belongs in ((below, inside_is_below), (above, not inside_is_below)):
            result = tilt_groups.compare(*answers([number, 0, 1, 2, 3, 4, 5, 6, 7], lambda n: True), LIMIT)
            others = [n for n in [0, 1, 2, 3, 4, 5, 6, 7] if n != number]
            assert result["groups"][name]["count"] == len(members(others)[name]) + belongs, (name, angles[number])
