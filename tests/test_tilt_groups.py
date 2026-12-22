"""Tests for the comparison of a run's answers by the direction and the size of the turn (tilt_groups.py)."""
import gzip
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

import augment  # noqa: E402
import splitfolder  # noqa: E402
import tilt_groups  # noqa: E402


def _rows(count, wrong=()):
    """Returns (rows, numbers) for pictures 0 to count - 1 of digit 3; those in `wrong` are answered with an 8."""
    rows = [{"item": f"key{n}", "truth": 3, "predictions": [{"label": 8 if n in wrong else 3, "confidence": 0.9},
                                                             {"label": 5, "confidence": 0.1}]} for n in range(count)]
    return rows, {f"key{n}": n for n in range(count)}


def test_a_positive_angle_is_left_and_the_size_limits_belong_to_neither_size():
    assert tilt_groups.group_names(20.0) == ["left"] and tilt_groups.group_names(-20.0) == ["right"]
    assert tilt_groups.group_names(14.9) == ["left", "small"] and tilt_groups.group_names(-35.1) == ["right", "large"]
    assert tilt_groups.group_names(15.0) == ["left"] and tilt_groups.group_names(35.0) == ["left"]
    assert tilt_groups.group_names(0.0) == ["small"]


def test_errors_on_one_side_only_lower_the_share_of_that_side_only():
    angles = [augment.tilt_angle(n, 45.0) for n in range(400)]
    wrong = [n for n, angle in enumerate(angles) if angle < 0][:50]
    found = tilt_groups.compare(*_rows(400, wrong), 45.0)
    left, right = found["groups"]["left"], found["groups"]["right"]
    assert left["share"] == 1.0 and right["count"] - right["correct"] == 50
    assert left["count"] + right["count"] == 400
    assert found["left_minus_right"]["gap"] == pytest.approx(50 / right["count"])
    assert found["left_minus_right"]["low"] > 0


def test_the_interval_of_a_difference_matches_newcombes_published_example():
    # Newcombe 1998, method 10, example (a): 56 of 70 against 48 of 80 gives 0.0524 to 0.3339
    found = tilt_groups.difference(tilt_groups.share(56, 70), tilt_groups.share(48, 80))
    assert found["gap"] == pytest.approx(0.2)
    assert found["low"] == pytest.approx(0.0524, abs=5e-4) and found["high"] == pytest.approx(0.3339, abs=5e-4)


def test_a_missing_or_foreign_answer_is_refused():
    rows, numbers = _rows(50)
    with pytest.raises(ValueError, match="not exactly"):
        tilt_groups.compare(rows[:-1], numbers, 45.0)
    with pytest.raises(ValueError, match="not exactly"):
        tilt_groups.compare(rows[:-1] + [{**rows[0], "item": "other"}], numbers, 45.0)


def test_a_run_folder_is_read_with_its_own_split_and_tilt(tmp_path, monkeypatch, capsys):
    part = [splitfolder.SplitRow(id=f"train/{n}", unit=None, classes={"3": 1}, shown=False, digest=None) for n in range(300)]
    monkeypatch.setattr(splitfolder, "read_part", lambda folder, name: part if (folder.name, name) == ("mnist-v1", "validation") else [])
    numbers = tilt_groups.picture_numbers(part)
    assert sorted(numbers.values()) == list(range(300))
    folder = tmp_path / "experiments" / "exp-001" / "run-001"
    (folder / "predictions").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"split": "mnist-v1", "val_tilt": 45.0}), encoding="utf-8")
    with gzip.open(folder / "predictions" / "validation.model.jsonl.gz", "wt", encoding="utf-8") as handle:
        for key in sorted(numbers):
            handle.write(json.dumps({"item": key, "truth": 3, "predictions": [{"label": 3, "confidence": 1.0}]}) + "\n")
    tilt_groups.main(["exp-001/run-001", "--artifact-root", str(tmp_path)])
    printed = capsys.readouterr().out
    assert "left   100.0%" in printed and "left minus right: +0.0 points" in printed and "can be chance" in printed
