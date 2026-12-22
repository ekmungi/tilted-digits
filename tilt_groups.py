"""Compares how well a finished run read the validation digits by the direction and the size of their turn.

A training run saves its answer for every validation picture, and the angle of a picture depends only on its number in
the MNIST training file (augment.tilt_angle). So the pictures can be sorted by their angle after the run, and nothing
has to be trained or predicted again. Two comparisons are made: digits turned to the left (anticlockwise, a positive
angle) against digits turned to the right, and digits turned by less than 15 degrees against digits turned by more
than 35 degrees.

Reads: the command line (EXP/RUN such as exp-001/run-001, --artifact-root), and from that run folder config.json (the
split and the largest tilt) and predictions/validation.model.jsonl.gz, with the validation part of the split.
Writes or returns: a table on the screen; nothing is written to disk. compare() returns the same numbers.
Used by: a person after a run, and tests/test_tilt_groups.py.
"""
import argparse
import json
import math

import augment
import data
import intervals
import paths
import rundata
import scoring
import splitfolder

SMALL_TURN, LARGE_TURN = 15.0, 35.0   # degrees; a turn between the two belongs to neither size group


def group_names(angle):
    """Returns the names of the groups a picture turned by `angle` degrees belongs to; an angle of 0 has no side."""
    names = ["left"] if angle > 0 else ["right"] if angle < 0 else []
    if abs(angle) < SMALL_TURN:
        names.append("small")
    elif abs(angle) > LARGE_TURN:
        names.append("large")
    return names


def share(correct, count):
    """Returns {"correct", "count", "share", "low", "high"} with the 95% Wilson interval; a group needs one picture."""
    if not count:
        raise ValueError("a group without pictures has no share of correct answers")
    low, high = intervals.wilson(correct, count)
    return {"correct": correct, "count": count, "share": correct / count, "low": low, "high": high}


def difference(first, second):
    """Returns {"gap", "low", "high"}: the share of `first` minus that of `second`, with Newcombe's 95% interval, which
    combines the Wilson intervals of the two groups. An interval that holds 0 means the gap can be chance."""
    gap = first["share"] - second["share"]
    below = math.hypot(first["share"] - first["low"], second["high"] - second["share"])
    above = math.hypot(first["high"] - first["share"], second["share"] - second["low"])
    return {"gap": gap, "low": gap - below, "high": gap + above}


def compare(rows, numbers, max_degrees):
    """Sorts the answers of a run by the angle of their picture and returns the shares and the two comparisons.

    Args:
        rows: the rows of the predictions file, each with "item", "truth" and "predictions".
        numbers: the number of each picture in the MNIST training file, by its item key.
        max_degrees: the largest tilt the pictures were given.

    Returns {"groups": {name: share}, "left_minus_right": difference, "small_minus_large": difference}.
    Raises ValueError when the rows are not exactly the pictures of `numbers`, because a missing answer would shift a share.
    """
    # 1. Refuse rows that are not exactly the validation pictures
    if len(rows) != len(numbers) or {row["item"] for row in rows} != set(numbers):
        raise ValueError("the saved answers are not exactly the validation pictures of the split")
    # 2. Count the pictures and the right answers of each group
    counts = {name: [0, 0] for name in ("left", "right", "small", "large")}
    for row in rows:
        right = scoring.answer(row) == row["truth"]
        for name in group_names(augment.tilt_angle(numbers[row["item"]], max_degrees)):
            counts[name][0] += right
            counts[name][1] += 1
    # 3. Turn the counts into shares and compare them
    groups = {name: share(*found) for name, found in counts.items()}
    return {"groups": groups, "left_minus_right": difference(groups["left"], groups["right"]),
            "small_minus_large": difference(groups["small"], groups["large"])}


def picture_numbers(split_rows):
    """Returns the number in the MNIST training file of each validation picture, by its item key."""
    return {rundata.item_key(data.MNIST_NAME, row.id): int(row.id.partition("/")[2]) for row in split_rows}


def of_run(exp, run_id, root=None):
    """Returns compare() for the validation answers of the run `run_id` of the experiment `exp`."""
    folder = paths.run_dir(exp, run_id, root)
    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    rows = rundata.read_predictions(folder / "predictions" / "validation.model.jsonl.gz")
    part = splitfolder.read_part(paths.split_dir(root, data.MNIST_NAME, settings["split"]), "validation")
    return compare(rows, picture_numbers(part), settings["val_tilt"])


def table(found):
    """Returns the comparison as lines of text, with every share in percent and every gap in percentage points."""
    lines = [f"{name:<6} {100 * part['share']:5.1f}%  ({100 * part['low']:.1f} to {100 * part['high']:.1f})  "
             f"{part['correct']} of {part['count']}" for name, part in found["groups"].items()]
    for name in ("left_minus_right", "small_minus_large"):
        part = found[name]
        verdict = "can be chance" if part["low"] <= 0 <= part["high"] else "larger than chance explains"
        lines.append(f"{name.replace('_', ' ')}: {100 * part['gap']:+.1f} points "
                     f"({100 * part['low']:+.1f} to {100 * part['high']:+.1f}), {verdict}")
    return "\n".join(lines)


def main(argv=None):
    """Prints the comparison of the run named on the command line."""
    parser = argparse.ArgumentParser(description="Compare the validation answers of a run by the turn of the digits")
    parser.add_argument("run", help="the run, such as exp-001/run-001")
    parser.add_argument("--artifact-root", default=None)
    args = parser.parse_args(argv)
    exp, _, run_id = args.run.partition("/")
    print(table(of_run(exp, run_id, args.artifact_root)))


if __name__ == "__main__":
    main()
