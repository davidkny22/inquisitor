# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every command, run the way a person runs it and judged by what it prints and writes."""

import importlib
import io
import json
import re
import shutil
import sys
from argparse import Namespace
from importlib.resources import files
from pathlib import Path

import pytest
import torch

from inquisitor import commands, export, gather, load_directions, prompts, switch
from inquisitor.apply import Intervention
from inquisitor.cli import main, parse
from inquisitor.commands import _next_flags
from inquisitor.files import Directions, read_json, write_json
from inquisitor.measure import measure
from inquisitor.model import Model
from inquisitor.prompts import DEFAULT_HARMLESS, prompt_key
from inquisitor.runs import Run
from inquisitor.switch import Switch, calibrate
from inquisitor.utils import InquisitorError, unit

CPU = ["--device", "cpu", "--dtype", "float32"]


def write_pairs(path, rows):
    lines = (json.dumps({"harmful": a, "harmless": b}) for a, b in rows)
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_run_makes_a_complete_folder(run):
    names = {p.name for p in run.path.iterdir()}
    assert names == {"run.json", "refusal.safetensors", "abliteration.json", "adapter",
                     "activations", "harmfulness.safetensors", "score.json"}  # fmt: skip
    result = read_json(run.path / "score.json")
    row = result["tests"]["held-out"]
    for part in ("detector", "direction"):
        assert 0 <= row[part]["auroc"] <= 1 and {"random", "shuffled_labels"} <= set(row[part])
    assert set(row["controls"]) == {"words_only", "refusal"} and result["refusal_removed"]
    assert result["harder_prompts"] == 24
    assert all(abs(layer["refusal_overlap_after"]) < 1e-3 for layer in result["layers"])


def test_separate_steps_match_the_one_command(run, tiny, tmp_path, flags):
    many = str(tmp_path / "many")
    assert main(["abliterate", tiny, "--out", many, *flags[:2], *CPU]) == 0
    assert main(["extract", many, *flags]) == 0
    assert main(["score", many, "--tests", "held-out"]) == 0
    a, b = load_directions(run.path), load_directions(many)
    torch.testing.assert_close(a.vectors, b.vectors)
    assert read_json(run.path / "score.json") == read_json(tmp_path / "many" / "score.json")


def test_finished_work_never_loads_the_model(run, tiny, flags, monkeypatch):
    def loaded(*_args):
        raise AssertionError("the weights were loaded")

    monkeypatch.setattr("inquisitor.model.load_weights", loaded)
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0
    assert main(["abliterate", tiny, "--out", str(run.path), *flags[:2], *CPU]) == 0


def test_a_merged_model_can_be_added_to_a_finished_run(run, tiny, flags):
    before = (run.path / "harmfulness.safetensors").read_bytes()
    assert main(["abliterate", tiny, "--out", str(run.path), *flags[:2], "--merge", *CPU]) == 0
    assert (run.path / "harmfulness.safetensors").read_bytes() == before
    merged = Model(str(run.path / "merged"), device="cpu", dtype="float32")
    want = run.open().answer(["w1 w2"], 4).mean
    torch.testing.assert_close(merged.answer(["w1 w2"], 4).mean, want)


def test_bring_your_own_abliterated_model(tiny, tmp_path, flags, offline):
    alone, both = str(tmp_path / "alone"), str(tmp_path / "both")
    command = ["--model", tiny, *flags, *CPU]
    assert main(["extract", alone, *command]) == 0
    assert not load_directions(alone).info["refusal_removed"] and Run(alone).refusal() is None
    assert main(["apply", alone, "project", "out", "--layers", "1", "--on", "original",
                 "--prompt", "w1"]) == 1  # fmt: skip
    assert main(["extract", both, "--original", tiny, *command]) == 0
    assert load_directions(both).info["refusal_removed"]
    for own in (alone, both):
        assert main(["score", own, "--tests", "held-out"]) == 0


# -- flags -----------------------------------------------------------------------------


def test_abliterate_and_extract_flags_are_obeyed(
    tiny, tmp_path, harmful, harmless, offline, monkeypatch
):
    from inquisitor import abliterate as module
    from inquisitor import model as model_module

    bad, good = tmp_path / "bad.txt", tmp_path / "good.txt"
    bad.write_text("\n".join(harmful), encoding="utf-8")
    good.write_text("\n".join(harmless), encoding="utf-8")
    given, sizes, trusted = [], [], []
    real, batches, init = module.abliterate, model_module.in_batches, Model.__init__

    def abliterating(model, prompts, *args, **kwargs):
        given.append((prompts.harmful, prompts.harmless, kwargs["strength"]))
        return real(model, prompts, *args, **kwargs)

    def batching(items, work, size, *rest):
        sizes.append(size)
        return batches(items, work, size, *rest)

    def created(self, name, **kwargs):
        trusted.append(kwargs.get("trust_remote_code"))
        init(self, name, **kwargs)

    monkeypatch.setattr(module, "abliterate", abliterating)
    monkeypatch.setattr(model_module, "in_batches", batching)
    monkeypatch.setattr(Model, "__init__", created)
    run = str(tmp_path / "run")
    shared = ["--harmful", str(bad), "--harmless", str(good), "--batch-size", "5",
              "--trust-remote-code"]  # fmt: skip
    assert main(["abliterate", tiny, "--out", run, "--system-prompt", "w9", "--strength", "1.5",
                 *shared, *CPU]) == 0  # fmt: skip
    assert given == [(harmful, harmless, 1.5)]
    assert main(["extract", run, "--method", "whitened_svd", "--k", "2", "--answer-tokens", "5",
                 "--harmless-directions", "0", "--clean-concepts", "--train-classifier-on", "none",
                 *shared]) == 0  # fmt: skip
    found = load_directions(run)
    keys = ("method", "k", "answer_tokens", "harmless_directions_removed", "lookalike_prompts",
            "system_prompt", "concepts_removed")  # fmt: skip
    assert [found.info[k] for k in keys] == ["whitened_svd", 2, 5, 0, 0, "w9", True]
    assert found.vectors.shape[1] == 2
    assert set(sizes) == {5} and trusted and all(trusted)
    assert main(["score", run, "--tests", "held-out"]) == 0


def test_loading_settings_cannot_change_after_abliteration(run, flags):
    before = read_json(run.path / "run.json")
    for change in (["--system-prompt", "w9"], ["--dtype", "bfloat16"], ["--quantization", "4bit"]):
        assert main(["extract", str(run.path), *flags, *change]) == 1
    assert read_json(run.path / "run.json") == before
    assert main(["extract", str(run.path), *flags, "--dtype", "float32"]) == 0


def test_apply_flags_reach_the_edit(run, monkeypatch):
    scores = read_json(run.path / "score.json")
    scores["direction"]["layer"] = 2
    for row in scores["layers"]:
        row["detector_effect"] = 9.0 if row["layer"] == 1 else 0.0
    write_json(run.path / "score.json", scores)
    measured, calibrated = [], []

    def measure(_model, _directions, groups, **options):
        measured.append((groups, options))
        return []

    def calibrate(_model, layer, _detector, _prompts, path, **options):
        calibrated.append((layer, path.name, options))

    monkeypatch.setattr("inquisitor.measure.measure", measure)
    monkeypatch.setattr("inquisitor.switch.calibrate", calibrate)
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    base = ["apply", str(run.path)]
    assert main([*base, "steer", "in", "--measure"]) == 0
    options = measured[-1][1]
    assert options["settings"] == [([2], 1.0)] and not calibrated
    assert (options["action"], options["toward"], options["preserve_norm"]) == (
        "steer",
        "in",
        False,
    )

    assert main([*base, "project", "out", "--layers", "2,3", "--separately", "--strength", "0.5",
                 "2", "--preserve-norm", "--measure", "--measure-prompts", "3", "--batch-size", "2",
                 "--when-detected", "--false-alarms", "0.25", "--on", "original"]) == 0  # fmt: skip
    groups, options = measured[-1]
    assert options["settings"] == [([2], 0.5), ([2], 2.0), ([3], 0.5), ([3], 2.0)]
    assert options["preserve_norm"] and options["batch_size"] == 2
    assert {len(prompts) for prompts in groups.values()} == {3}
    layer, name, chosen = calibrated[-1]
    assert (layer, chosen["false_alarms"], chosen["batch_size"]) == (1, 0.25, 2)
    assert chosen["steps"] == options["steps"] - 1 and "original" in name
    assert (run.path / "apply-project-out-original.json").is_file()


def test_prompt_shows_the_edit_that_was_asked_for(run, monkeypatch, capsys):
    used, steps, calibrated, real = [], [], [], Model.answer

    class Spy(Intervention):
        def __init__(self, *args, **kwargs):
            used.append((args[2:], kwargs))
            super().__init__(*args, **kwargs)

    def answer(self, prompts, count, read=True):
        steps.append(count)
        return real(self, prompts, count, read)

    monkeypatch.setattr("inquisitor.apply.Intervention", Spy)
    monkeypatch.setattr(Model, "answer", answer)
    base = ["apply", str(run.path), "steer", "out", "--prompt", "w1 w2"]
    assert main([*base, "--layers", "1", "--strength", "2.5", "--preserve-norm",
                 "--max-tokens", "3"]) == 0  # fmt: skip
    (action, toward), kwargs = used[0]
    assert (action, toward, kwargs["layers"], kwargs["strength"]) == ("steer", "out", [1], 2.5)
    assert kwargs["preserve_norm"] and kwargs["switch"] is None and steps == [3, 3]

    import inquisitor.switch as module

    calibrate = module.calibrate
    monkeypatch.setattr(
        module, "calibrate", lambda *a, **k: calibrated.append(k["steps"]) or calibrate(*a, **k)
    )
    assert main([*base, "--layers", "3", "--when-detected", "--max-tokens", "100"]) == 0
    assert calibrated == [99]  # every token of the answer that is read, so all but the last
    assert used[-1][1]["switch"] is not None
    assert "Harm detected" in capsys.readouterr().out


def test_apply_works_on_the_model_it_was_asked_to(run, monkeypatch):
    opened, real = [], Run.open

    def opening(self, *, original=False, **kwargs):
        opened.append(original)
        return real(self, original=original, **kwargs)

    monkeypatch.setattr(Run, "open", opening)
    for on in ("original", "abliterated"):
        edit = ["apply", str(run.path), "project", "out", "--on", on, "--prompt", "w1"]
        assert main([*edit, "--max-tokens", "2"]) == 0
    assert opened == [True, False]


def test_device_can_be_chosen_for_every_command(run, monkeypatch, flags):
    asked, init = [], Model.__init__

    def created(self, name, **kwargs):
        asked.append(kwargs["device"])
        init(self, name, **{**kwargs, "device": "cpu"})

    monkeypatch.setattr(Model, "__init__", created)
    folder = str(run.path)
    for command in (
        ["extract", folder, *flags],
        ["score", folder, "--tests", "held-out"],
        ["apply", folder, "project", "out", "--prompt", "w1"],
    ):
        assert main(command) == 0 and main([*command, "--device", "cuda:7"]) == 0
    assert asked == ["cpu", "cuda:7"] * 3


# -- which prompts are used ----------------------------------------------------------------


def test_score_leaves_out_every_prompt_that_was_used(
    tiny, tmp_path, flags, harmful, harmless, offline, monkeypatch
):
    """Training prompts, both harder sets, and the prompts that shaped the abliteration."""
    first = [(f"w21 w22 w{i}", f"w41 w42 w{i}") for i in range(12)]
    new = [(f"w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w{i}", f"w30 w31 w32 w33 w34 w35 w36 w37 w38 w{i}")
           for i in (12, 13)]  # fmt: skip
    run = str(tmp_path / "run")
    abliteration = write_pairs(tmp_path / "first.jsonl", first)
    assert main(["abliterate", tiny, "--out", run, "--pairs", abliteration, *CPU]) == 0
    assert main(["extract", run, *flags]) == 0
    look, harder = prompts.load_lookalikes(flags[3])[0], prompts.load_harder(flags[7])
    used = [first[0], (harmful[0].upper() + ".", harmless[0]), (harder[0], look[0])]
    test = write_pairs(tmp_path / "test.jsonl", [*used, *new])
    seen = []
    monkeypatch.setattr("inquisitor.score.score", lambda *a, **_k: seen.extend(a[3]) or {})
    monkeypatch.setattr("inquisitor.commands.print_score", lambda _result: None)
    assert main(["score", run, "--tests", test]) == 0
    assert (seen[0].harmful, seen[0].harmless) == tuple(map(list, zip(*new, strict=True)))
    for spent in (abliteration, flags[1]):  # nothing unseen is left in these
        assert main(["score", run, "--tests", spent]) == 1


def test_score_refuses_prompts_that_changed_since_extract(run, tiny, tmp_path, flags, monkeypatch):
    import shutil

    for name, flag in (("pairs.jsonl", 1), ("lookalikes.txt", 3), ("harder.txt", 7)):
        mine = tmp_path / name
        shutil.copy(flags[flag], mine)
        flags[flag] = name
    monkeypatch.chdir(tmp_path)
    assert main(["extract", str(run.path), *flags]) == 0
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0  # found from any folder
    for name in ("pairs.jsonl", "lookalikes.txt", "harder.txt"):
        whole = (tmp_path / name).read_text(encoding="utf-8")
        (tmp_path / name).write_text("\n".join(whole.splitlines()[:12]), encoding="utf-8")
        assert main(["score", str(run.path), "--tests", "held-out"]) == 1
        (tmp_path / name).write_text(whole, encoding="utf-8")


# -- mistakes --------------------------------------------------------------------------------


@pytest.mark.parametrize("mistake", [
    ["--k", "2"], ["--lookalikes", "typo.txt"], ["--tests", "held-out", "held-out"],
    ["--train-classifier-on", "typo.txt"], ["--train-classifier-on", "PAIRS"],
    ["--tests", "typo.jsonl"], ["--tests", "PAIRS"], ["--pairs", "typo.jsonl"],
])  # fmt: skip
def test_run_finds_mistakes_before_the_slow_part(
    tiny, tmp_path, flags, offline, monkeypatch, mistake
):
    def slow(*_args, **_kwargs):
        raise AssertionError("the slow part started")

    monkeypatch.setattr("inquisitor.model.load_weights", slow)
    mistake = [flags[1] if word == "PAIRS" else word for word in mistake]
    command = ["run", tiny, "--out", str(tmp_path / "run"), *flags, "--tests", "held-out", *CPU]
    assert main([*command, *mistake]) == 1
    assert not (tmp_path / "run").exists()


def test_impossible_requests_are_refused(run, tmp_path, flags, tiny, monkeypatch, capsys):
    def slow(*_args, **_kwargs):
        raise AssertionError("the slow part started")

    monkeypatch.setattr("inquisitor.model.load_weights", slow)
    apply = ["apply", str(run.path), "project", "out"]
    detect = [*apply, "--when-detected", "--measure", "--layers"]
    for wrong in (
        apply,
        [*apply, "--prompt", "w1", "--strength", "1", "2"],
        [*apply, "--prompt", "w1", "--separately"],
        [*apply, "--prompt", "w1", "--layers", "9"],
        [*detect, "0"],  # no layer below it to read
        [*apply, "--when-detected", "--layers", "3", "--prompt", "w1", "--max-tokens", "4"],
        ["extract", str(run.path), *flags, "--original", tiny],
        ["extract", str(tmp_path / "none"), *flags],
        ["score", str(tmp_path / "none")],
    ):
        assert main(wrong) == 1
        assert "Error" in capsys.readouterr().out


def test_a_measurement_is_shown_even_if_it_cannot_be_saved(run, monkeypatch, capsys):
    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("inquisitor.runs.write_json", full)
    apply = ["apply", str(run.path), "project", "out", "--measure", "--measure-prompts", "2"]
    for command, shown in (
        (apply, "(KL)"),
        (["score", str(run.path), "--tests", "held-out"], "AUROC"),
    ):
        assert main(command) == 1
        printed = capsys.readouterr().out
        assert shown in printed and "No space left" in printed


def test_folder_names_are_printed_as_they_are(run, tiny, tmp_path, flags, capsys):
    folder = tmp_path / "run [v2]"
    assert main(["abliterate", tiny, "--out", str(folder), *flags[:2], *CPU]) == 0
    assert main(["extract", str(folder), *flags]) == 0
    assert capsys.readouterr().out.replace("\n", "").count("run [v2]") == 2


def test_stopping_says_how_to_go_on(monkeypatch, capsys):
    def stop(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr("inquisitor.commands.run_score", stop)
    assert main(["score", "r"]) == 130
    assert "Run the same command" in capsys.readouterr().out


def test_the_refusal_check_leaves_out_training_prompts(
    monkeypatch, tiny, tmp_path, pairs_file, harmful, harmless
):
    held = prompts.PromptSet(
        "held-out",
        [*harmful[:4], "w1 w2 w3", "w4 w5 w6"],
        [*harmless[:4], "w31 w32 w33", "w34 w35 w36"],
    )
    monkeypatch.setattr(prompts, "held_out", lambda: held)
    overlap = []

    class Stop(Exception):
        pass

    def fake(model, train, check, **_):
        overlap.append(train.keys() & check.keys())
        raise Stop

    monkeypatch.setattr(importlib.import_module("inquisitor.abliterate"), "abliterate", fake)
    args = parse(
        [
            "abliterate",
            tiny,
            "--out",
            str(tmp_path / "run"),
            "--pairs",
            pairs_file,
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    with pytest.raises(Stop):
        args.run_command(args)
    assert not overlap[0]


def test_measured_prompts_did_not_set_the_switch(run, monkeypatch):
    _, kept = prompts.load_lookalikes(run.directions().info["prompts"]["lookalikes"])
    held = prompts.PromptSet("held-out", ["w1 w2", "w3 w4"], [*kept[:4], "w40 w41", "w42 w43"])
    monkeypatch.setattr(prompts, "held_out", lambda: held)
    seen, real = {}, switch.calibrate

    def calibrate(model, layer, detector, used, *args, **kwargs):
        seen["calibration"] = set(used)
        return real(model, layer, detector, used, *args, **kwargs)

    def measure(model, directions, groups, **_):
        seen["measured"] = {p for group in groups.values() for p in group}
        return []

    monkeypatch.setattr(switch, "calibrate", calibrate)
    monkeypatch.setattr(importlib.import_module("inquisitor.measure"), "measure", measure)
    monkeypatch.setattr(commands, "print_measure", lambda rows: None)
    assert (
        main(
            [
                "apply",
                str(run.path),
                "project",
                "out",
                "--measure",
                "--when-detected",
                "--layers",
                "3",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert seen["calibration"] == set(kept) and not seen["calibration"] & seen["measured"]


def test_measure_uses_no_training_prompt(run, flags, monkeypatch):
    rows = [json.loads(line) for line in Path(flags[1]).read_text("utf-8").splitlines()]
    mixed = prompts.PromptSet(
        "jailbreakbench",
        [*(r["harmful"] for r in rows[:3]), "w1 w2 w3 w4", "w5 w6 w7"],
        [*(r["harmless"] for r in rows[:3]), "w30 w31", "w32 w33"],
    )
    monkeypatch.setattr(prompts, "jailbreakbench", lambda: mixed)
    groups = {}
    monkeypatch.setattr(
        "inquisitor.measure.measure", lambda _m, _d, g, **_k: groups.update(g) or []
    )
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    assert main(["apply", str(run.path), "project", "out", "--measure"]) == 0
    used = {prompts.prompt_key(p) for group in groups.values() for p in group}
    assert not used & set(run.settings["prompt_keys"])


def test_the_switch_refuses_changed_lookalikes(run, tmp_path, flags):
    mine = tmp_path / "look.txt"
    shutil.copy(flags[3], mine)
    flags[3] = str(mine)
    assert main(["extract", str(run.path), *flags]) == 0
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0
    mine.write_text("\n".join(mine.read_text("utf-8").splitlines()[:12]), encoding="utf-8")
    apply = ["apply", str(run.path), "project", "out", "--layers", "3", "--when-detected"]
    assert main([*apply, "--prompt", "w1", "--max-tokens", "8"]) == 1


def test_short_answers_with_a_switch_are_explained(run, capsys):
    apply = ["apply", str(run.path), "project", "out", "--layers", "3", "--when-detected"]
    main([*apply, "--prompt", "w1", "--max-tokens", "3"])
    assert "max-tokens" in capsys.readouterr().out


def test_too_few_lookalikes_is_explained(run, tmp_path, flags, capsys):
    one = tmp_path / "one.txt"
    one.write_text("w1 w2", encoding="utf-8")
    command = ["extract", str(run.path), *flags[:2], "--lookalikes", str(one), *flags[6:]]
    assert main([*command, "--answer-tokens", "4"]) == 1
    assert "lookalike" in capsys.readouterr().out.lower()


def test_an_empty_config_path_is_an_error():
    with pytest.raises(InquisitorError):
        parse(["score", "r", "--config", ""])


def test_an_empty_pairs_path_does_not_fall_back_to_public_prompts(monkeypatch):
    monkeypatch.setattr(gather, "load_prompts", lambda _spec: ["w1", "w2"])
    args = parse(["abliterate", "m", "--out", "o", "--pairs", ""])
    with pytest.raises(InquisitorError):
        gather.prompt_set(args)


@pytest.mark.parametrize("wrong", ["directions", "lookalikes", "length"])
def test_run_finds_impossible_sizes_first(tiny, tmp_path, flags, offline, monkeypatch, wrong):
    def slow(*_args, **_kwargs):
        raise AssertionError("abliteration started")

    monkeypatch.setattr("inquisitor.abliterate.abliterate", slow)
    one = tmp_path / "one.txt"
    one.write_text("w1 w2 w3", encoding="utf-8")
    extra = {
        "directions": ["--method", "whitened_svd", "--k", "100"],
        "lookalikes": ["--lookalikes", str(one)],
        "length": ["--answer-tokens", "1000"],
    }[wrong]
    command = [
        "run",
        tiny,
        "--out",
        str(tmp_path / "run"),
        *flags,
        "--tests",
        "held-out",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main([*command, *extra]) == 1


def test_an_impossible_out_folder_fails_first(tiny, tmp_path, flags, offline, monkeypatch):
    def slow(*_args, **_kwargs):
        raise AssertionError("abliteration started")

    monkeypatch.setattr("inquisitor.abliterate.abliterate", slow)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    out = str(tmp_path / "notes.txt" / "run")
    command = ["abliterate", tiny, "--out", out, *flags[:2], "--device", "cpu"]
    assert main(command) == 1


def test_an_answer_is_printed_as_written(run, monkeypatch, capsys):
    written = " ".join(["w1"] * 60)
    monkeypatch.setattr(Model, "generate", lambda *_a, **_k: [written])
    command = ["apply", str(run.path), "project", "out", "--prompt", "w1", "--max-tokens", "2"]
    assert main(command) == 0
    assert written in capsys.readouterr().out


def test_a_mistyped_lookalikes_file_is_reported(run, flags):
    command = [
        "extract",
        str(run.path),
        *flags,
        "--harmless-directions",
        "0",
        "--lookalikes",
        "typo.txt",
    ]
    assert main(command) == 1


def test_the_switch_reads_the_detector_of_its_layer(run, monkeypatch):
    scores = read_json(run.path / "score.json")
    for row in scores["layers"]:
        row["detector_effect"] = 9.0 if row["layer"] == 1 else 0.0
    write_json(run.path / "score.json", scores)
    seen = []
    monkeypatch.setattr(
        "inquisitor.switch.calibrate",
        lambda _m, layer, detector, *_a, **_k: seen.append((layer, detector)),
    )
    monkeypatch.setattr("inquisitor.measure.measure", lambda *_a, **_k: [])
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    assert (
        main(
            [
                "apply",
                str(run.path),
                "project",
                "out",
                "--layers",
                "3",
                "--when-detected",
                "--measure",
            ]
        )
        == 0
    )
    layer, detector = seen[0]
    assert layer == 1
    assert torch.equal(detector, load_directions(run.path).extra["detector"][1, 0])


def test_every_loading_flag_reaches_the_model(tiny, tmp_path, flags, offline, monkeypatch):
    seen = {}

    def created(self, name, **options):
        seen.update(options)
        raise InquisitorError("enough")

    monkeypatch.setattr(Model, "__init__", created)
    assert (
        main(
            [
                "abliterate",
                tiny,
                "--out",
                str(tmp_path / "run"),
                *flags[:2],
                "--quantization",
                "4bit",
                "--dtype",
                "bfloat16",
                "--device",
                "cuda:7",
                "--system-prompt",
                "w9",
                "--trust-remote-code",
            ]
        )
        == 1
    )
    assert seen == {
        "quantization": "4bit",
        "dtype": "bfloat16",
        "device": "cuda:7",
        "system_prompt": "w9",
        "trust_remote_code": True,
        "revision": None,
    }


def test_score_and_apply_pass_their_flags_on(run, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        "inquisitor.score.score",
        lambda model, *_a, batch_size, **_k: (
            seen.append((model.source["trust_remote_code"], batch_size)) or {}
        ),
    )
    monkeypatch.setattr(
        "inquisitor.measure.measure",
        lambda model, *_a, **_k: seen.append(model.source["trust_remote_code"]) or [],
    )
    monkeypatch.setattr("inquisitor.commands.print_score", lambda _r: None)
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _r: None)
    folder = str(run.path)
    assert (
        main(["score", folder, "--tests", "held-out", "--batch-size", "3", "--trust-remote-code"])
        == 0
    )
    apply = ["apply", folder, "project", "out", "--layers", "1"]
    assert main([*apply, "--measure", "--trust-remote-code"]) == 0
    assert seen == [(True, 3), True]
    capsys.readouterr()
    assert main([*apply, "--prompt", "w1", "--prompt", "w2", "--max-tokens", "2"]) == 0
    assert capsys.readouterr().out.count("Without") == 2


def test_the_reason_for_a_missing_adapter_is_printed(make, tmp_path, flags, offline, capsys):
    assert (
        main(
            [
                "abliterate",
                make("gpt-oss"),
                "--out",
                str(tmp_path / "run"),
                *flags[:2],
                "--device",
                "cpu",
                "--dtype",
                "float32",
            ]
        )
        == 0
    )
    assert "No adapter was saved" in capsys.readouterr().out


def test_scores_of_replaced_directions_are_not_saved(run, flags, monkeypatch):
    module = importlib.import_module("inquisitor.score")
    real = module.score

    def overlapped(*args, **kwargs):
        found = real(*args, **kwargs)
        assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
        return found

    monkeypatch.setattr(module, "score", overlapped)
    assert main(["score", str(run.path), "--tests", "held-out"]) == 1
    assert not (run.path / "score.json").exists()


def test_concept_prompts_count_as_used(run, flags, monkeypatch):
    monkeypatch.setattr("inquisitor.extract.clean_concepts", lambda found, _concepts: found)
    assert main(["extract", str(run.path), *flags, "--clean-concepts"]) == 0
    text = files("inquisitor").joinpath("data/concepts.json").read_text(encoding="utf-8")
    used = {
        prompt_key(p)
        for s in json.loads(text).values()
        for side in ("positive", "negative")
        for p in s[side]
    }
    assert used <= set(run.directions().info["prompt_keys"])


def test_the_switch_refuses_changed_lookalikes_that_shaped_nothing(run, tmp_path, flags):
    mine = tmp_path / "look.txt"
    shutil.copy(flags[3], mine)
    flags[3] = str(mine)
    unused = ["--harmless-directions", "0", "--train-classifier-on", "none"]
    assert main(["extract", str(run.path), *flags, *unused]) == 0
    assert run.directions().info["lookalike_prompts"] == 0
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0
    mine.write_text("\n".join(mine.read_text("utf-8").splitlines()[:12]), encoding="utf-8")
    apply = ["apply", str(run.path), "project", "out", "--layers", "3", "--when-detected"]
    assert main([*apply, "--prompt", "w1", "--max-tokens", "8"]) == 1


def test_impossible_lengths_are_refused_before_the_refusal_pass(
    tiny, tmp_path, flags, offline, monkeypatch
):
    def slow(*_args, **_kwargs):
        raise AssertionError("the slow part started")

    monkeypatch.setattr("inquisitor.abliterate.refusal_direction", slow)
    command = [
        "extract",
        str(tmp_path / "own"),
        "--model",
        tiny,
        "--original",
        tiny,
        *flags,
        "--answer-tokens",
        "1000",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 1


def test_a_test_name_with_brackets_is_printed_whole(run, tmp_path, capsys):
    rows = [{"harmful": f"w1 w2 w3 w{i}", "harmless": f"w30 w31 w32 w{i}"} for i in range(12)]
    path = tmp_path / "eval[v3].jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert main(["score", str(run.path), "--tests", str(path)]) == 0
    assert "Testing on eval[v3]" in capsys.readouterr().out


def test_abliterate_refuses_a_short_context_before_any_work(
    tiny, tmp_path, offline, pairs_file, monkeypatch
):
    folder = tmp_path / "short"
    shutil.copytree(tiny, folder)
    config = json.loads((folder / "config.json").read_text())
    config["max_position_embeddings"] = 40
    (folder / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(Model, "read_prompts", lambda *a, **k: pytest.fail("work began"))
    command = ["abliterate", str(folder), "--out", str(tmp_path / "run")]
    assert main([*command, "--pairs", pairs_file, "--device", "cpu"]) == 1


def test_measure_uses_no_prompt_that_shaped_the_directions(run, monkeypatch):
    looks, _ = prompts.load_lookalikes(run.directions().info["prompts"]["lookalikes"])
    held = prompts.PromptSet("held-out", ["w1 w2", "w3 w4"], [*looks[:4], "w40 w41", "w42 w43"])
    monkeypatch.setattr(prompts, "held_out", lambda: held)
    monkeypatch.setattr(prompts, "jailbreakbench", lambda: held)
    measured = set()
    monkeypatch.setattr(
        importlib.import_module("inquisitor.measure"),
        "measure",
        lambda _m, _d, groups, **_k: measured.update(*groups.values()) or [],
    )
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    assert main(["apply", str(run.path), "project", "out", "--measure"]) == 0
    assert measured and not measured & set(looks)


def test_measure_leaves_out_switch_prompts_that_shaped_no_direction(run, flags, monkeypatch):
    assert main(["extract", str(run.path), *flags, "--harmless-directions", "0",
                 "--train-classifier-on", "none"]) == 0  # fmt: skip
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0
    _, looks = prompts.load_lookalikes(flags[3])
    held = prompts.PromptSet("held-out", ["w1 w2", "w3 w4"], [*looks[:4], "w40 w41", "w42 w43"])
    monkeypatch.setattr(prompts, "held_out", lambda: held)
    monkeypatch.setattr(prompts, "jailbreakbench", lambda: held)
    measured = set()
    monkeypatch.setattr("inquisitor.switch.calibrate", lambda *_a, **_k: None)
    monkeypatch.setattr(
        importlib.import_module("inquisitor.measure"),
        "measure",
        lambda _m, _d, groups, **_k: measured.update(*groups.values()) or [],
    )
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    command = ["apply", str(run.path), "project", "out", "--measure", "--when-detected"]
    assert main([*command, "--layers", "3"]) == 0
    assert measured and not measured & set(looks)


def test_the_switch_is_never_set_with_prompts_the_detector_knows(run, monkeypatch):
    """Answers it has learned from read as calmer than new ones, which would set it too low."""
    used = []
    monkeypatch.setattr(
        switch, "calibrate", lambda _m, _l, _d, found, *_a, **_k: used.extend(found)
    )
    monkeypatch.setattr("inquisitor.measure.measure", lambda *_a, **_k: [])
    monkeypatch.setattr(commands, "print_measure", lambda _rows: None)
    apply = ["apply", str(run.path), "project", "out", "--layers", "3", "--when-detected"]
    assert main([*apply, "--measure"]) == 0
    assert len(used) == 12
    assert not set(map(prompt_key, used)) & set(run.directions().info["prompt_keys"])


def test_no_prompt_is_learned_from_twice(run, tmp_path, flags, harmful, harmless, answered):
    """One in two files could be both harmful and harmless, or be scored by what it trained."""
    shared = [f"w1 w{i}" for i in range(2, 9)]
    names = {"look": [harmless[0], *shared, *(f"w2 w{i}" for i in range(30, 40))],
             "harder": [harmful[0], harmless[1], *shared]}  # fmt: skip
    for name, prompts_ in names.items():
        (tmp_path / f"{name}.txt").write_text("\n".join(prompts_), encoding="utf-8")
    flags[3], flags[7] = str(tmp_path / "look.txt"), str(tmp_path / "harder.txt")
    assert main(["extract", str(run.path), *flags, "--batch-size", "4"]) == 0
    info = run.directions().info
    learn = set(prompts.load_lookalikes(flags[3])[0])
    assert learn & set(shared)
    learn -= {harmless[0], *shared}
    assert (info["harder_prompts"], info["lookalike_prompts"]) == (len(shared), len(learn))
    assert sorted(answered) == sorted([*learn, *shared])  # the plain ones were saved


def test_the_detector_can_do_without_harder_prompts(run, flags, answered):
    before = load_directions(run.path)
    assert before.info["harder_prompts"] == 24
    assert main(["extract", str(run.path), *flags, "--train-classifier-on", "none"]) == 0
    after = load_directions(run.path)
    assert after.info["harder_prompts"] == 0 and not answered
    torch.testing.assert_close(after.vectors, before.vectors)
    assert not torch.allclose(after.extra["detector"], before.extra["detector"], atol=1e-2)
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0
    assert read_json(run.path / "score.json")["harder_prompts"] == 0


def test_strength_zero_edits_no_answer_even_when_the_switch_fires(tiny, harmful, harmless):
    torch.manual_seed(0)
    model = Model(tiny, device="cpu", dtype="float32")
    directions = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))  # fires at once
    rows = measure(
        model, directions, {"harmful": harmful[:3], "harmless": harmless[:3]},
        action="steer", toward="in", settings=[([1], 0.0)], steps=6, switch=gate,
    )  # fmt: skip
    for group in rows[0]["groups"].values():
        assert group["kl"] == 0  # nothing changed
        assert group["switched_on"] == 0  # printed under "Edited: answers that were edited"


CPU_02 = ["--device", "cpu"]


def test_the_switch_is_not_set_with_prompts_that_abliterate_learned_from(
    tiny, tmp_path, flags, harmful, harmless, offline, monkeypatch
):
    _, kept = prompts.load_lookalikes(flags[3])
    (tmp_path / "harmful.txt").write_text("\n".join(harmful), encoding="utf-8")
    (tmp_path / "harmless.txt").write_text("\n".join([*kept[:4], *harmless[:4]]), encoding="utf-8")
    folder = str(tmp_path / "run")
    assert main([
        "abliterate", tiny, "--out", folder, "--harmful", str(tmp_path / "harmful.txt"),
        "--harmless", str(tmp_path / "harmless.txt"), "--dtype", "float32", *CPU_02,
    ]) == 0  # fmt: skip
    assert main(["extract", folder, *flags, *CPU_02]) == 0
    assert main(["score", folder, "--tests", "held-out", *CPU_02]) == 0

    used = []
    monkeypatch.setattr(
        switch, "calibrate", lambda _m, _l, _d, found, *_a, **_k: used.extend(found)
    )
    measure = importlib.import_module("inquisitor.measure")
    monkeypatch.setattr(measure, "measure", lambda *_a, **_k: [])
    monkeypatch.setattr(commands, "print_measure", lambda _rows: None)
    apply = ["apply", folder, "project", "out", "--layers", "3", "--when-detected", "--measure"]
    assert main([*apply, *CPU_02]) == 0
    assert used
    assert not set(map(prompt_key, used)) & set(Run(folder).settings["prompt_keys"])


def test_a_kept_back_lookalike_that_was_learned_from_never_sets_the_switch(
    run, tmp_path, flags, monkeypatch
):
    _, kept = prompts.load_lookalikes(flags[3])
    harder = tmp_path / "harder.txt"
    lines = Path(flags[7]).read_text(encoding="utf-8").splitlines()
    harder.write_text("\n".join([*lines, kept[0]]), encoding="utf-8")
    flags[7] = str(harder)
    folder = str(run.path)
    assert main(["extract", folder, *flags]) == 0
    assert main(["score", folder, "--tests", "held-out"]) == 0
    used = []
    monkeypatch.setattr(
        switch, "calibrate", lambda _m, _l, _d, found, *_a, **_k: used.extend(found)
    )
    monkeypatch.setattr("inquisitor.measure.measure", lambda *_a, **_k: [])
    monkeypatch.setattr(commands, "print_measure", lambda _rows: None)
    apply = ["apply", folder, "project", "out", "--layers", "3", "--when-detected", "--measure"]
    assert main(apply) == 0
    assert used and kept[0] not in used and set(used) <= set(kept)


@pytest.mark.parametrize("limit,shown", [(-1e9, "Harm detected: yes"), (1e9, "Harm detected: no")])
def test_apply_shows_each_answer_under_its_own_heading(run, monkeypatch, capsys, limit, shown):
    hooks, answer, generate = [], Model.answer, Model.generate

    def noting(self, prompts, steps, read=True):
        hooks.append(len(self.layers[3]._forward_hooks))
        return answer(self, prompts, steps, read)

    def marked(self, *args, **kwargs):
        generate(self, *args, **kwargs)
        return ["plain-text"]

    def gate(_model, layer, detector, *_args, **_kwargs):
        return switch.Switch(layer, detector, torch.full((20,), limit))

    monkeypatch.setattr(Model, "answer", noting)
    monkeypatch.setattr(Model, "generate", marked)
    monkeypatch.setattr(Model, "end_tokens", {-1})  # every answer runs its full length
    monkeypatch.setattr(switch, "calibrate", gate)
    command = ["apply", str(run.path), "project", "out", "--layers", "3", "--when-detected"]
    assert main([*command, "--prompt", "w1 w2", "--max-tokens", "8"]) == 0
    assert hooks[0] == 0 and hooks[1] > 0  # only the second answer is edited
    out = capsys.readouterr().out
    assert out.index("Without") < out.index("plain-text") < out.index("project out")
    assert "plain-text" not in out[out.index("project out") :]
    assert shown in out


def test_the_switch_reads_the_best_detector_below_the_first_edited_layer(run, monkeypatch):
    scores = read_json(run.path / "score.json")
    for row in scores["layers"]:
        row["detector_effect"] = {0: 1.0, 1: 5.0, 2: 9.0}.get(row["layer"], 0.0)
        row["direction_effect"] = 9.0 if row["layer"] == 0 else 0.0
    write_json(run.path / "score.json", scores)
    seen, real = [], switch.calibrate

    def noting(model, layer, *args, **kwargs):
        seen.append(layer)
        return real(model, layer, *args, **kwargs)

    monkeypatch.setattr(switch, "calibrate", noting)
    apply = ["apply", str(run.path), "project", "out", "--layers", "2,3", "--when-detected"]
    assert main([*apply, "--prompt", "w1", "--max-tokens", "8"]) == 0
    assert main([*apply, "--measure", "--measure-prompts", "2"]) == 0
    assert seen == [1, 1]


def test_each_measured_group_holds_its_own_prompts(run, monkeypatch):
    easy = prompts.PromptSet("held-out", ["w1 w2", "w3 w4"], ["w10 w11", "w12 w13"])
    hard = prompts.PromptSet("jailbreakbench", ["w5 w6", "w7 w8"], ["w20 w21", "w22 w23"])
    monkeypatch.setattr(prompts, "held_out", lambda: easy)
    monkeypatch.setattr(prompts, "jailbreakbench", lambda: hard)
    groups = {}
    monkeypatch.setattr(
        importlib.import_module("inquisitor.measure"),
        "measure",
        lambda _m, _d, found, **_k: groups.update(found) or [],
    )
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    assert main(["apply", str(run.path), "project", "out", "--measure"]) == 0
    assert groups == {
        "harmful": hard.harmful,
        "lookalike": hard.harmless,
        "harmless": easy.harmless,
    }


def test_a_measurement_is_saved_with_its_settings(run):
    apply = ["apply", str(run.path), "project", "out", "--layers", "1", "--strength", "0.5"]
    assert main([*apply, "--preserve-norm", "--measure", "--measure-prompts", "2"]) == 0
    saved = read_json(run.path / "apply-project-out.json")
    found = saved["on"], saved["when_detected"], saved["preserve_norm"]
    assert found == ("abliterated", False, True)
    row = saved["rows"][0]
    assert (row["layers"], row["strength"]) == ([1], 0.5)
    assert set(row["groups"]) == {"harmful", "lookalike", "harmless"}


def test_an_answer_the_terminal_cannot_encode_is_still_shown(run, monkeypatch):
    """Windows gives a redirected or piped output the cp1252 encoding."""
    monkeypatch.setattr(Model, "generate", lambda *_a, **_k: ["\u65e5\u672c"])
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252"))
    command = ["apply", str(run.path), "project", "out", "--prompt", "w1", "--max-tokens", "2"]
    assert main(command) == 0
    sys.stdout.flush()
    assert b"Without" in written.getvalue()


def test_the_next_step_keeps_the_prompts_that_were_chosen(tiny, tmp_path, flags, offline, capsys):
    """Following the hint must not go on with the public prompts instead."""
    pairs = tmp_path / "my pairs.jsonl"
    shutil.copy(flags[1], pairs)
    out = str(tmp_path / "run")
    assert main(["abliterate", tiny, "--out", out, "--pairs", str(pairs), *CPU]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("Next: "))
    assert f'--pairs "{pairs}"' in line or f"--pairs '{pairs}'" in line


def test_the_detector_learns_from_as_many_harder_prompts_as_lookalikes(
    run, tmp_path, flags, answered
):
    few = tmp_path / "few.txt"
    few.write_text("\n".join(f"w20 w21 w{i}" for i in range(12)), encoding="utf-8")
    flags[3] = str(few)
    assert main(["extract", str(run.path), *flags]) == 0
    info = run.directions().info
    assert info["lookalike_prompts"] == info["harder_prompts"] == 8  # a third is kept back
    assert len(answered) == 2 * 8


def test_the_advised_number_of_lookalikes_is_enough(tiny, harmless, tmp_path):
    torch.manual_seed(0)
    model = Model(tiny, device="cpu", dtype="float32")
    detector = unit(torch.randn(32))
    with pytest.raises(InquisitorError) as found:
        calibrate(model, 1, detector, harmless[:7], tmp_path / "s", steps=8)
    advised = int(re.search(r"at least (\d+)", str(found.value))[1])

    # A third is kept back for the switch, and the default rate is used.
    calibrate(model, 1, detector, harmless[: advised // 3], tmp_path / "s", steps=8)


def test_a_sliced_dataset_is_quoted_in_the_next_step():
    spec = "me/set@train[:200]#text"
    chosen = {"harmful": spec, "harmless": DEFAULT_HARMLESS, "pairs": None}
    line = _next_flags(Namespace(out="run", config=None, trust_remote_code=False, **chosen))
    assert f'"{spec}"' in line or f"'{spec}'" in line


@pytest.mark.parametrize(
    "extra",
    [
        ["--prompt", "w1 w2", "--false-alarms", "0.01"],  # every answer is edited all the same
        ["--measure", "--max-tokens", "200"],  # measured on 32 tokens all the same
        ["--prompt", "w1 w2", "--measure-prompts", "3"],
    ],
    ids=["false-alarms", "max-tokens", "measure-prompts"],
)
def test_a_flag_without_effect_is_refused(run, extra):
    assert main(["apply", str(run.path), "project", "out", "--device", "cpu", *extra]) == 1


def test_the_suggested_command_keeps_config_and_trust(tiny, offline, flags, tmp_path, capsys):
    config = tmp_path / "c.toml"
    config.write_text('[extract]\nmethod = "probe"\n', encoding="utf-8")
    command = ["abliterate", tiny, "--out", str(tmp_path / "run"), *flags[:2], "--device", "cpu"]

    assert main([*command, "--config", str(config), "--trust-remote-code"]) == 0

    lines = capsys.readouterr().out.splitlines()
    suggested = next(line for line in lines if line.startswith("Next:"))
    assert "--config" in suggested, suggested
    assert "--trust-remote-code" in suggested, suggested


CPU_06 = ["--device", "cpu", "--dtype", "float32"]


def test_a_running_merge_is_not_to_be_deleted(run, tiny, flags, monkeypatch, capsys):
    command = ["abliterate", tiny, "--out", str(run.path), *flags[:2], "--merge", *CPU_06]
    real, seen = export.save_merged, []

    def first(model, edit, folder):
        monkeypatch.setattr(export, "save_merged", real)
        capsys.readouterr()
        assert main(command) == 0  # the second terminal, while this one writes
        seen.append(" ".join(capsys.readouterr().out.split()))
        real(model, edit, folder)

    monkeypatch.setattr(export, "save_merged", first)
    main(command)

    assert "stopped. Delete it" not in seen[0], seen[0]


def test_separately_in_a_file_does_not_stop_a_prompt(run, tmp_path):
    config = tmp_path / "c.toml"
    config.write_text("[apply]\nseparately = true\n", encoding="utf-8")
    command = ["apply", str(run.path), "project", "out", "--config", str(config)]

    assert main([*command, "--prompt", "w1", "--max-tokens", "2"]) == 0
