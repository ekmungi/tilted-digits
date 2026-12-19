"""Tests of the reason of a run: its form on the card, and the check that refuses a run without one before it starts.

Reads: nothing outside the temporary folders the tests build.
Writes or returns: nothing; each test asserts on the check's problems, its notes or its refusal.
Used by: pytest, run by whoever changes expcard.py or rungate.py.
"""
import cards
import expcard
import paths
import pytest
import rungate

WHY = "Repeats Run 1 with random start 1, to see how much the result varies."


def entry(**changes):
    """Returns one valid reason, with the given parts changed."""
    return {"reason": WHY, "written": "2026-12-17", "afterwards": False, **changes}


def check(root, run="run-001", kind="training", task="digit recognition", experiment="exp-001"):
    """Runs the check for one run of the experiment below `root`, as train.py does."""
    return rungate.check(paths.run_dir(experiment, run, root), task=task, kind=kind, code_dir=root)


class TestTheForm:
    def test_a_card_without_reasons_stays_valid(self):
        card = cards.card()
        card.pop("run_reasons")
        assert expcard.problems(card) == []

    def test_a_reason_for_each_run_is_valid(self):
        assert expcard.problems(cards.card(run_reasons={"run-001": entry(), "run-002": entry(afterwards=True)})) == []

    @pytest.mark.parametrize("reasons, words", [
        (None, "run_reasons must be an object"), ([], "run_reasons must be an object"),
        ({"run-001": WHY}, "run_reasons.run-001 must be an object"),
        ({"run-001": {"reason": WHY}}, "must hold exactly"),
        ({"run-001": entry(reason=" ")}, "run_reasons.run-001.reason is missing or empty"),
        ({"run-001": entry(reason="x" * 141)}, "longer than 140 characters"),
        ({"run-001": entry(reason="It is one. It is two.")}, "more than 1 sentence"),
        ({"run-001": entry(reason="two\nlines")}, "one line"),
        ({"run-001": entry(reason="After IS" + "S-0" + "12")}, "record number"),
        ({"run-001": entry(written="17 December")}, "run_reasons.run-001.written"),
        ({"run-001": entry(afterwards="no")}, "run_reasons.run-001.afterwards"),
        ({"a/run": entry()}, "a run folder")])
    def test_another_form_is_refused_and_named(self, reasons, words):
        assert any(words in problem for problem in expcard.problems(cards.card(run_reasons=reasons)))

    @pytest.mark.parametrize("value, valid", [(["title"], True), ([], False), (["problem"], False), ("title", False),
                                              (["title", "title"], False), ([["title"]], False)])
    def test_only_the_headline_can_be_marked_as_written_afterwards(self, value, valid):
        found = expcard.problems(cards.card(title="One network", written_afterwards=value))
        assert (found == []) is valid

    def test_a_mark_without_a_headline_is_refused(self):
        assert any("written_afterwards" in p for p in expcard.problems(cards.card(written_afterwards=["title"])))

    @pytest.mark.parametrize("field, valid", [("run_reasons.run-002", True), ("run_reasons", False), ("run_reasons.", False),
                                              ("run_reasons.a/b", False)])
    def test_a_changed_reason_leaves_a_trace_that_names_its_run(self, field, valid):
        card = cards.card(corrections=[{"date": "2026-12-17", "field": field, "was": WHY}])
        assert (expcard.problems(card) == []) is valid


class TestTheCheckBeforeARun:
    def test_a_run_with_its_reason_starts(self, tmp_path):
        cards.write(tmp_path, cards.card(run_reasons={"run-002": entry()}))
        check(tmp_path, "run-002")

    @pytest.mark.parametrize("reasons", [{}, {"run-001": entry()}])
    def test_a_run_without_one_is_refused_and_told_what_to_add(self, tmp_path, reasons):
        cards.write(tmp_path, cards.card(run_reasons=reasons))
        with pytest.raises(SystemExit) as refused:
            check(tmp_path, "run-002")
        said = str(refused.value)
        assert "run-002 has no reason" in said and "colabtool card reason" in said and "Drive" in said

    def test_a_card_from_before_reasons_needs_one_for_its_next_run(self, tmp_path):
        card = cards.card()
        card.pop("run_reasons")
        cards.write(tmp_path, card)
        with pytest.raises(SystemExit, match="run-001 has no reason"):
            check(tmp_path)

    @pytest.mark.parametrize("started", ["run.json", "attempts.jsonl", "summary.json"])
    def test_a_run_that_started_before_reasons_existed_can_be_resumed(self, tmp_path, started):
        cards.write(tmp_path, cards.card(run_reasons={}))
        folder = paths.run_dir("exp-001", "run-001", tmp_path)
        folder.mkdir(parents=True)
        (folder / started).write_text("{}", encoding="utf-8")
        check(tmp_path)

    def test_a_run_with_a_folder_for_each_model_can_be_resumed(self, tmp_path):
        cards.write(tmp_path, cards.card(run_reasons={}))
        folder = paths.run_dir("exp-001", "run-001", tmp_path) / "model-a"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text("{}", encoding="utf-8")
        rungate.check(folder, task="digit recognition", kind="training", code_dir=tmp_path)

    def test_an_empty_run_folder_is_no_start(self, tmp_path):
        cards.write(tmp_path, cards.card(run_reasons={}))
        paths.run_dir("exp-001", "run-001", tmp_path).mkdir(parents=True)
        with pytest.raises(SystemExit, match="no reason"):
            check(tmp_path)

    def test_a_model_folder_below_the_run_takes_the_reason_of_the_run(self, tmp_path):
        cards.write(tmp_path, cards.card(run_reasons={"run-001": entry()}))
        rungate.check(paths.run_dir("exp-001", "run-001", tmp_path) / "model-a", task="digit recognition", kind="training",
                      code_dir=tmp_path)

    def test_a_closed_experiment_names_only_that_it_is_closed(self, tmp_path):
        closed = {"verdict": "measured", "summary": "It reads most digits.", "runs": ["run-001"], "closed": "2026-12-12T12:00:00+00:00"}
        cards.write(tmp_path, cards.card(run_reasons={}, outcome=closed))
        with pytest.raises(SystemExit) as refused:
            check(tmp_path, "run-002")
        assert "was closed" in str(refused.value) and "no reason" not in str(refused.value)

    def test_a_run_in_scratch_needs_none(self, tmp_path):
        assert check(tmp_path, "smoke-001", experiment="scratch") == []
