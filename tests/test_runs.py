# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run folder is complete, or says that it is not. It never mixes two models."""

import importlib
import json
import shutil
from itertools import product
from pathlib import Path

import pytest
import torch
import transformers
import transformers as tf
from conftest import SIZES, make_tokenizer
from peft import PeftModel
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from inquisitor import export, files, load_directions, methods
from inquisitor.abliterate import layer_strengths
from inquisitor.cli import main
from inquisitor.edits import RefusalEdit
from inquisitor.files import load_tensors, read_json, write_json
from inquisitor.model import Model
from inquisitor.runs import DIRECTIONS, Run
from inquisitor.utils import InquisitorError, unit

CPU = ["--device", "cpu", "--dtype", "float32"]


def contents(run):
    """Every file that describes the model or its directions, by content."""
    kept = (p for p in run.path.rglob("*") if p.is_file() and p.parent.name != "activations")
    return {str(p.relative_to(run.path)): p.read_bytes() for p in kept}


def stopping(monkeypatch, name, error=KeyboardInterrupt):
    def stop(*_args, **_kwargs):
        raise error

    patch = pytest.MonkeyPatch()
    patch.setattr(name, stop)
    return patch


def fewer(tmp_path, flags, count=12):
    """The same prompt files with fewer pairs."""
    lines = Path(flags[1]).read_text(encoding="utf-8").splitlines()[:count]
    path = tmp_path / "fewer.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return ["--pairs", str(path), *flags[2:]]


# -- an interruption or a failure -----------------------------------------------------


def test_new_directions_never_sit_beside_old_scores(run, flags):
    assert (run.path / "score.json").is_file()
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert run.directions().info["method"] == "probe"
    assert not (run.path / "score.json").exists()


def test_scores_of_other_directions_are_refused(run, flags):
    scores = read_json(run.path / "score.json")
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert not (run.path / "score.json").exists()
    write_json(run.path / "score.json", scores)  # as if two commands had overlapped
    with pytest.raises(InquisitorError, match="other directions"):
        run.scores(run.directions())


def test_work_is_picked_up_where_it_stopped(tiny, tmp_path, flags, offline, answered, monkeypatch):
    """Abliteration is not repeated, and neither is any prompt that was answered."""
    command = ["run", tiny, "--out", str(tmp_path / "run"), *flags, "--tests", "held-out", *CPU]
    patch = stopping(monkeypatch, "inquisitor.extract.harmfulness")
    assert main(command) == 130
    patch.undo()
    done = len(answered)
    assert main(command) == 0
    assert len(answered) - done == 48  # only the test prompts


# -- other people's files ----------------------------------------------------------------


def test_a_folder_with_other_files_is_refused_untouched(tiny, tmp_path, flags, offline):
    project = tmp_path / "project"
    (project / "merged").mkdir(parents=True)
    mine = [project / "merged" / "notes.txt", project / "apply-patch.json", project / "x.py"]
    for path in mine:
        path.write_text("mine", encoding="utf-8")
    assert main(["abliterate", tiny, "--out", str(project), *flags[:2], *CPU]) == 1
    assert main(["extract", str(project), "--model", tiny, *flags, *CPU]) == 1
    assert sorted(p for p in project.rglob("*") if p.is_file()) == sorted(mine)
    assert main(["abliterate", tiny, "--out", str(mine[2]), *flags[:2], *CPU]) == 1
    assert mine[2].read_text(encoding="utf-8") == "mine"


def test_the_model_being_read_is_never_deleted(run, tiny, flags):
    assert main(["abliterate", tiny, "--out", str(run.path), *flags[:2], "--merge", *CPU]) == 0
    merged = run.path / "merged"
    before = contents(run)
    assert main(["abliterate", str(merged), "--out", str(run.path), *flags[:2], *CPU]) == 1
    assert main(["extract", str(run.path), "--model", str(merged), *flags, *CPU]) == 1
    assert main(["extract", str(run.path), "--model", tiny, "--original", str(merged), *flags]) == 1
    assert contents(run) == before
    assert (
        main(["extract", str(run.path.parent / "new"), "--model", str(merged), *flags, *CPU]) == 0
    )


# -- two models, or one that changed -----------------------------------------------------


def test_two_folders_with_one_relative_name_are_two_models(
    make, tmp_path, flags, offline, monkeypatch
):
    found = {}
    models = (("llama", "a", "one"), ("qwen3", "b", "one"), ("qwen3", "b", "two"))
    for (kind, home, out), code in zip(models, (0, 1, 0), strict=True):
        (tmp_path / home).mkdir(exist_ok=True)
        shutil.copytree(make(kind), tmp_path / home / "model", dirs_exist_ok=True)
        monkeypatch.chdir(tmp_path / home)
        assert main(["extract", str(tmp_path / out), "--model", "model", *flags, *CPU]) == code
        found[out] = load_directions(tmp_path / out).extra["harmful_mean"]
    assert not torch.allclose(found["one"], found["two"])


def test_results_of_another_model_are_refused(run):
    settings = read_json(run.path / "run.json")
    write_json(run.path / "run.json", {**settings, "edit": "0" * 16})
    for read in (run.directions, run.refusal):
        with pytest.raises(InquisitorError, match="another model"):
            read()
    write_json(run.path / "run.json", {**settings, "format": 0})
    with pytest.raises(InquisitorError, match="another version"):
        run.directions()


def test_every_result_names_its_model(run):
    assert (
        main(["apply", str(run.path), "project", "out", "--measure", "--measure-prompts", "2"]) == 0
    )
    edit, directions = run.settings["edit"], run.directions()
    for name in ("score.json", "apply-project-out.json", "abliteration.json"):
        found = read_json(run.path / name)
        assert found["edit"] == edit
        assert found.get("directions", directions.identity) == directions.identity
    for name in ("refusal.safetensors", "harmfulness.safetensors"):
        assert load_tensors(run.path / name)[1]["edit"] == edit


# -- what the folder holds ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kind", ["llama", "gemma3", "gemma3-vision", "gpt-oss", "qwen3.5", "gemma4-vision"]
)
def test_the_folder_opens_as_the_edit_that_was_asked_for(make, kind, tmp_path, flags, offline):
    run, prompts = Run(tmp_path / "run"), ["w1 w2 w3", "w4 w5"]
    command = [
        "abliterate",
        make(kind),
        "--out",
        str(run.path),
        *flags[:2],
        "--strength",
        "2",
        *CPU,
    ]
    assert main(command) == 0
    expected = Model(make(kind), device="cpu", dtype="float32")
    plain = expected.answer(prompts, 4).mean
    vectors = load_directions(run.path / "refusal.safetensors").vectors[:, 0]
    expected.remove_refusal(RefusalEdit(vectors, layer_strengths(4, 2.0)))
    want = expected.answer(prompts, 4).mean
    torch.testing.assert_close(run.open().answer(prompts, 4).mean, want)
    torch.testing.assert_close(run.open(original=True).answer(prompts, 4).mean, plain)
    assert not torch.allclose(want, plain, rtol=1e-2)
    assert (run.path / "adapter").is_dir() == (kind != "gpt-oss")


def test_a_shared_folder_cannot_turn_on_remote_code(run, tiny, tmp_path, flags):
    command = ["abliterate", tiny, "--out", str(tmp_path / "new"), *flags[:2], *CPU]
    assert main([*command, "--trust-remote-code"]) == 0
    assert "trust_remote_code" not in json.dumps(Run(tmp_path / "new").settings)
    settings = read_json(run.path / "run.json")
    settings["loading"]["trust_remote_code"] = True
    write_json(run.path / "run.json", settings)
    assert run.open()._options["trust_remote_code"] is False


def test_adapter_names_its_commit(tiny, tmp_path, flags, offline, monkeypatch):
    commit = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr("inquisitor.model.version_of", lambda name, config: commit)
    out = tmp_path / "run"
    command = [
        "abliterate",
        tiny,
        "--out",
        str(out),
        *flags[:2],
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 0
    assert read_json(out / "adapter" / "adapter_config.json")["revision"] == commit


def test_interrupted_merge_is_written_again(run, tiny, flags, monkeypatch):
    command = [
        "abliterate",
        tiny,
        "--out",
        str(run.path),
        *flags[:2],
        "--merge",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("transformers.modeling_utils.safe_save_file", full)
        assert main(command) == 1
    assert main(command) == 0
    assert (run.path / "merged" / "model.safetensors").is_file()


def test_foreign_run_json_is_left_alone(tiny, tmp_path, flags, offline):
    project = tmp_path / "project"
    (project / "adapter").mkdir(parents=True)
    (project / "run.json").write_text('{"name": "my experiment", "format": 1}')
    (project / "adapter" / "weights.bin").write_text("mine")
    command = [
        "abliterate",
        tiny,
        "--out",
        str(project),
        *flags[:2],
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 1
    assert (project / "adapter" / "weights.bin").read_text() == "mine"
    assert (project / "run.json").read_text() == '{"name": "my experiment", "format": 1}'


def test_rerun_keeps_measurements(run, tiny, flags):
    apply = ["apply", str(run.path), "project", "out", "--measure", "--measure-prompts", "2"]
    assert main(apply) == 0
    again = [
        "run",
        tiny,
        "--out",
        str(run.path),
        *flags,
        "--tests",
        "held-out",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(again) == 0
    assert (run.path / "apply-project-out.json").is_file()


def test_naming_the_same_dtype_is_no_change(tiny, tmp_path, flags, offline):
    out = str(tmp_path / "run")
    first = ["abliterate", tiny, "--out", out, *flags[:2], "--device", "cpu"]
    assert main(first) == 0
    assert main([*first, "--dtype", "float32"]) == 0
    assert main(["extract", out, *flags, "--dtype", "float32"]) == 0


def test_auto_dtype_follows_the_run(tiny, tmp_path, flags, offline, monkeypatch):
    out = tmp_path / "run"
    command = ["run", tiny, "--out", str(out), *flags, "--tests", "held-out", "--device", "cpu"]
    assert main(command) == 0
    before = (out / "harmfulness.safetensors").read_bytes()
    monkeypatch.setattr(
        "inquisitor.model.pick_dtype",
        lambda name, device: torch.bfloat16 if name == "auto" else getattr(torch, name),
    )
    again = ["abliterate", tiny, "--out", str(out), *flags[:2], "--merge", "--device", "cpu"]
    assert main(again) == 0
    assert (out / "harmfulness.safetensors").read_bytes() == before


def test_failed_save_keeps_the_scores(run, flags, monkeypatch):
    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("inquisitor.files.save_file", full)
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 1
    assert (run.path / "score.json").is_file()


def test_missing_refusal_file_is_repaired(run, tiny, flags):
    (run.path / "refusal.safetensors").unlink()
    command = [
        "abliterate",
        tiny,
        "--out",
        str(run.path),
        *flags[:2],
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 0
    assert (run.path / "refusal.safetensors").is_file()


def test_own_model_missing_refusal_is_an_error(tiny, tmp_path, flags, offline):
    own = tmp_path / "own"
    command = [
        "extract",
        str(own),
        "--model",
        tiny,
        "--original",
        tiny,
        *flags,
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 0
    (own / "refusal.safetensors").unlink()
    assert main(["extract", str(own), *flags]) == 1


def test_mismatched_original_is_a_clear_error(tiny, tmp_path, flags, offline):
    other = tmp_path / "small"
    tf.LlamaForCausalLM(tf.LlamaConfig(**{**SIZES, "num_hidden_layers": 2})).save_pretrained(other)
    make_tokenizer().save_pretrained(other)
    command = [
        "extract",
        str(tmp_path / "own"),
        "--model",
        tiny,
        "--original",
        str(other),
        *flags,
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 1


def test_user_files_beside_results_survive(run, flags):
    mine = run.path / "apply-notes.json"
    mine.write_text("mine")
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert mine.read_text() == "mine"


def test_the_adapter_a_run_saves_is_the_edit_of_the_run(tiny, tmp_path, flags, offline):
    out = tmp_path / "run"
    assert (
        main(
            [
                "abliterate",
                tiny,
                "--out",
                str(out),
                *flags[:2],
                "--device",
                "cpu",
                "--dtype",
                "float32",
            ]
        )
        == 0
    )
    model = Run(out).open()
    encoded = model.encode(["w1 w2 w3"])
    base = transformers.AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32)
    with torch.no_grad():
        plain = base(**encoded).logits
        want = model.module(**encoded).logits
        got = PeftModel.from_pretrained(base, str(out / "adapter")).eval()(**encoded).logits
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    assert (want - plain).abs().max() > 1e-3


def test_a_hub_run_is_reopened_at_its_commit(run, monkeypatch):
    settings = read_json(run.path / "run.json")
    settings.update(model={"name": "org/m", "version": "a" * 40}, strength=None)
    write_json(run.path / "run.json", settings)
    seen = {}

    def created(self, name, **options):
        seen.update(options)
        raise InquisitorError("enough")

    monkeypatch.setattr(Model, "__init__", created)
    with pytest.raises(InquisitorError):
        run.open()
    assert seen["revision"] == "a" * 40


def test_an_impossible_merge_is_refused_before_anything_is_saved(make, tmp_path, flags, offline):
    assert (
        main(
            [
                "abliterate",
                make("gpt-oss"),
                "--out",
                str(tmp_path / "run"),
                *flags[:2],
                "--merge",
                "--device",
                "cpu",
                "--dtype",
                "float32",
            ]
        )
        == 1
    )
    assert not (tmp_path / "run").exists()


def test_a_folder_with_an_old_directory_is_still_somebody_elses(tmp_path, tiny, flags, offline):
    project = tmp_path / "project"
    (project / ".old").mkdir(parents=True)
    (project / ".old" / "thesis.txt").write_text("mine")
    (project / "run.json").write_text('{"name": "my experiment", "format": 1}')
    command = [
        "abliterate",
        tiny,
        "--out",
        str(project),
        *flags[:2],
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 1
    assert (project / ".old" / "thesis.txt").read_text() == "mine"
    assert (project / "run.json").read_text() == '{"name": "my experiment", "format": 1}'


def test_your_own_model_follows_the_precision_of_the_run(
    tiny, tmp_path, flags, offline, monkeypatch
):
    out = tmp_path / "own"
    command = ["extract", str(out), "--model", tiny, "--original", tiny, *flags, "--device", "cpu"]
    assert main(command) == 0
    assert main(["score", str(out), "--tests", "held-out"]) == 0
    monkeypatch.setattr(
        "inquisitor.model.pick_dtype",
        lambda name, device: torch.bfloat16 if name == "auto" else getattr(torch, name),
    )
    assert main(command) == 0
    assert (out / "score.json").is_file()


def test_a_full_disk_while_merging_is_a_clear_error(run, tiny, flags, monkeypatch, capsys):
    def full(*_args, **_kwargs):
        raise SafetensorError("I/O error: No space left on device")

    monkeypatch.setattr("transformers.modeling_utils.safe_save_file", full)
    command = [
        "abliterate",
        tiny,
        "--out",
        str(run.path),
        *flags[:2],
        "--merge",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 1
    assert "No space" in capsys.readouterr().out


def test_an_empty_folder_of_yours_is_left_alone(run, flags):
    (run.path / "merged").mkdir()
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert (run.path / "merged").is_dir()


def test_a_deleted_merged_model_is_written_again(run, tiny, flags):
    command = [
        "abliterate",
        tiny,
        "--out",
        str(run.path),
        *flags[:2],
        "--merge",
        "--device",
        "cpu",
        "--dtype",
        "float32",
    ]
    assert main(command) == 0
    shutil.rmtree(run.path / "merged")
    assert main(command) == 0
    assert (run.path / "merged" / "model.safetensors").is_file()


def test_your_own_merged_folder_is_not_overwritten(run, tiny, flags):
    (run.path / "merged").mkdir()
    mine = run.path / "merged" / "config.json"
    mine.write_text("mine", encoding="utf-8")
    main(
        [
            "abliterate",
            tiny,
            "--out",
            str(run.path),
            *flags[:2],
            "--merge",
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    assert mine.read_text(encoding="utf-8") == "mine"


def test_a_deleted_adapter_is_written_again(run, tiny, flags):
    shutil.rmtree(run.path / "adapter")
    assert main(["abliterate", tiny, "--out", str(run.path), *flags[:2], *CPU]) == 0
    assert (run.path / "adapter" / "adapter_model.safetensors").is_file()


def test_writing_the_adapter_again_keeps_the_results(run, tiny, tmp_path, flags):
    kept = ("harmfulness.safetensors", "score.json")
    before = {name: (run.path / name).read_bytes() for name in kept}
    edit = run.settings["edit"]
    (run.path / "adapter").rename(tmp_path / "moved-adapter")  # the user takes it elsewhere

    command = ["abliterate", tiny, "--out", str(run.path), *flags[:2]]
    assert main([*command, "--device", "cpu", "--dtype", "float32"]) == 0

    assert run.settings["edit"] == edit  # the same model, abliterated the same way
    assert (run.path / "adapter" / "adapter_model.safetensors").is_file()
    for name in kept:
        assert (run.path / name).is_file(), name
        assert (run.path / name).read_bytes() == before[name], name


def test_new_directions_leave_the_merged_model_alone(run, tiny, flags):
    folder = str(run.path)
    assert main(["abliterate", tiny, "--out", folder, *flags[:2], "--merge", *CPU]) == 0
    before = (run.path / "merged" / "model.safetensors").read_bytes()
    assert main(["extract", folder, *flags, "--method", "probe"]) == 0
    assert (run.path / "merged" / "model.safetensors").read_bytes() == before
    assert (run.path / "merged" / "model.safetensors").is_file()


def test_your_own_model_gets_the_refusal_direction_of_its_original(
    tiny, tmp_path, flags, offline, finished
):
    mine = tmp_path / "mine"
    shutil.copytree(tiny, mine)
    torch.manual_seed(1)
    weights = load_file(Path(tiny) / "model.safetensors")
    changed = {key: value + 0.05 * torch.randn_like(value) for key, value in weights.items()}
    save_file(changed, mine / "model.safetensors", metadata={"format": "pt"})
    out = tmp_path / "own"
    command = ["extract", str(out), "--model", str(mine), "--original", tiny, *flags, *CPU]
    assert main(command) == 0
    run = Run(out)
    assert run.open(device="cpu").name == str(mine.resolve())
    assert run.open(original=True, device="cpu").name == str(Path(tiny).resolve())
    # abliterate found this from the same original and the same pairs
    want = load_directions(finished[0] / "refusal.safetensors")
    torch.testing.assert_close(run.refusal().vectors, want.vectors)
    torch.testing.assert_close(run.refusal().gap, want.gap)


def test_no_result_outlives_its_directions(run, flags, monkeypatch):
    monkeypatch.setattr("inquisitor.measure.measure", lambda *_a, **_k: [])
    monkeypatch.setattr("inquisitor.commands.print_measure", lambda _rows: None)
    folder, on_both = str(run.path), ("abliterated", "original")
    for action, toward, on in product(("project", "steer"), ("out", "in"), on_both):
        assert main(["apply", folder, action, toward, "--on", on, "--measure"]) == 0
    for on in on_both:
        command = ["apply", folder, "project", "out", "--on", on, "--layers", "3"]
        assert main([*command, "--when-detected", "--prompt", "w1", "--max-tokens", "8"]) == 0
    made = [*run.path.glob("apply-*.json"), *run.path.glob("switch-*.safetensors")]
    assert len(made) == 10
    assert main(["extract", folder, *flags, "--method", "probe"]) == 0
    assert not [path.name for path in made if path.exists()]


def test_a_rerun_stays_on_the_commit_of_its_folder(run, tmp_path, flags, monkeypatch):
    """A new commit on the Hub, even to the model card, must not throw away finished work."""
    settings = read_json(run.path / "run.json")
    source = {"name": "org/m", "version": "a" * 40}
    write_json(run.path / "run.json", {**settings, "model": source, "original": source})
    asked = []

    def created(self, name, **options):
        asked.append((name, options.get("revision")))
        raise InquisitorError("enough")

    monkeypatch.setattr(Model, "__init__", created)
    for name in ("org/m", "org/other"):
        assert main(["abliterate", name, "--out", str(run.path), *flags[:2]]) == 1
        assert main(["extract", str(run.path), "--model", name, *flags]) == 1
    assert main(["abliterate", "org/m", "--out", str(tmp_path / "new"), *flags[:2]]) == 1
    pinned, free = ("org/m", "a" * 40), ("org/other", None)
    assert asked == [pinned, pinned, free, free, ("org/m", None)]
    assert run.commit_of("org/m") == "a" * 40 and run.commit_of("org/other") is None


def test_a_tokenizer_that_cannot_be_written_is_a_clear_error(run, tiny, flags, monkeypatch, capsys):
    def full(*_args, **_kwargs):
        raise Exception("No space left on device")  # what the tokenizers library raises

    monkeypatch.setattr("transformers.PreTrainedTokenizerFast.save_pretrained", full)
    command = ["abliterate", tiny, "--out", str(run.path), *flags[:2], "--merge", *CPU]
    assert main(command) == 1 and "No space" in capsys.readouterr().out
    assert not (run.path / "merged").exists() and not list(run.path.glob("merged-*"))


def test_a_lost_adapter_on_other_hardware_keeps_the_results(tiny, tmp_path, flags, offline):
    folder = tmp_path / "run"
    command = ["abliterate", tiny, "--out", str(folder), *flags[:2], "--device", "cpu"]
    assert main([*command, "--dtype", "bfloat16"]) == 0  # what a GPU would have picked
    assert main(["extract", str(folder), *flags]) == 0
    (folder / "adapter").rename(tmp_path / "moved-adapter")

    assert main(command) == 0  # no --dtype, and a CPU picks float32

    assert (folder / "harmfulness.safetensors").is_file()
    assert read_json(folder / "run.json")["loading"]["dtype"] == "bfloat16"


def test_a_second_extract_keeps_the_runs_system_prompt(tiny, offline, flags, tmp_path):
    out = tmp_path / "run"
    command = ["extract", str(out), "--model", tiny, "--original", tiny, *flags, "--device", "cpu"]
    assert main([*command, "--system-prompt", "w1 w2"]) == 0

    code = main([*command, "--method", "probe"])

    assert code == 1 or Run(out).settings["loading"]["system_prompt"] == "w1 w2"


# -- one folder, one model ---------------------------------------------------------------


@pytest.fixture
def slow(monkeypatch):
    """Fail if a command gets as far as loading any weights."""

    def load(*_args, **_options):
        raise AssertionError("the slow part started")

    monkeypatch.setattr("inquisitor.model.load_weights", load)


@pytest.mark.parametrize("change,named", [
    (["--strength", "3"], "--strength"), (["--system-prompt", "w9"], "--system-prompt"),
    (["--dtype", "bfloat16"], "--dtype"), (["--pairs", "FEWER"], "set of prompts"),
])  # fmt: skip
def test_other_settings_need_another_folder(
    run, tiny, tmp_path, flags, slow, capsys, change, named
):
    """A forgotten or changed flag must never cost what is there already."""
    before = contents(run)
    other = fewer(tmp_path, flags)[1]
    change = [other if word == "FEWER" else word for word in change]
    for command in (
        ["abliterate", tiny, "--out", str(run.path), *flags[:2], *CPU, *change],
        ["run", tiny, "--out", str(run.path), *flags, "--tests", "held-out", *CPU, *change],
    ):
        assert main(command) == 1
        said = " ".join(capsys.readouterr().out.split())
        assert f"was made with another {named}" in said and "choose a new folder" in said
    assert contents(run) == before


def test_another_model_needs_another_folder(run, tiny, make, flags, slow, capsys):
    before, folder = contents(run), str(run.path)
    for command, said in (
        (["abliterate", make("qwen3"), "--out", folder, *flags[:2]], "made with another model."),
        (["extract", folder, "--model", make("qwen3"), *flags], "made by abliterate."),
        (["extract", folder, "--model", tiny, "--original", tiny, *flags], "made by abliterate."),
    ):
        assert main([*command, *CPU]) == 1
        printed = " ".join(capsys.readouterr().out.split())
        assert said in printed and "choose a new folder" in printed
    assert contents(run) == before


def test_other_prompts_can_follow_where_they_describe_no_model(
    tiny, tmp_path, flags, offline, capsys
):
    """Without an original, no refusal direction comes from the prompts."""
    alone, both = str(tmp_path / "alone"), str(tmp_path / "both")
    other = fewer(tmp_path, flags)
    for folder, more, code in ((alone, [], 0), (both, ["--original", tiny], 1)):
        command = ["extract", folder, "--model", tiny, *more, *CPU]
        assert main([*command, *flags]) == 0
        assert main([*command, *other]) == code


def test_a_model_that_changed_on_disk_needs_another_folder(tiny, tmp_path, flags, offline, capsys):
    folder = tmp_path / "mine"
    shutil.copytree(tiny, folder)
    command = ["extract", str(tmp_path / "run"), "--model", str(folder), *flags, *CPU]
    assert main(command) == 0
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes())
    with pytest.raises(InquisitorError, match="has changed"):
        Run(tmp_path / "run").open()
    assert main(command) == 1
    assert "another model" in " ".join(capsys.readouterr().out.split())


FIRST_FILES = [
    "refusal.safetensors",
    "adapter_model.safetensors",
    "adapter_config.json",
    "run.json",
]


@pytest.mark.parametrize("last", FIRST_FILES)
def test_a_first_save_that_stops_can_be_run_again(tiny, tmp_path, flags, offline, last):
    """Whatever file was the last to be written, and with the same settings or others."""
    from inquisitor import files

    out, real = tmp_path / "run", files._replace
    command = ["abliterate", tiny, "--out", str(out), *flags[:2], *CPU]

    def stop(path, write):
        real(path, write)
        if Path(path).name == last:
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(files, "_replace", stop)
        assert main(command) == 130
    with pytest.raises(InquisitorError, match="did not finish"):
        _ = Run(out).settings
    assert main([*command, "--strength", "2"]) == 0
    assert Run(out).settings["strength"] == 2 and Run(out).holds(Run(out).settings["edit"])
    assert load_directions(out / "refusal.safetensors").info["strength"] == 2


def test_a_stopped_extract_keeps_everything(run, tiny, tmp_path, flags, monkeypatch):
    before = contents(run)
    patch = stopping(monkeypatch, "inquisitor.extract.harmfulness")
    assert main(["extract", str(run.path), *fewer(tmp_path, flags)]) == 130
    patch.undo()
    assert contents(run) == before
    for typo in (["--lookalikes", "typo.txt"], ["--model", "no/such"], ["--k", "2"]):
        assert main(["extract", str(run.path), *flags, *typo]) == 1
        assert contents(run) == before


def test_your_own_model_is_picked_up_where_it_stopped(
    tiny, tmp_path, flags, offline, answered, monkeypatch
):
    command = ["extract", str(tmp_path / "own"), "--model", tiny, "--original", tiny, *flags, *CPU]
    patch = stopping(monkeypatch, "inquisitor.extract.harmfulness")
    assert main(command) == 130
    patch.undo()
    done = len(answered)
    assert main(command) == 0 and len(answered) == done
    assert Run(tmp_path / "own").directions().info["refusal_removed"]


def test_other_directions_take_the_place_of_the_old_ones_and_say_so(run, flags, capsys):
    before = {k: v for k, v in contents(run).items() if k not in ("score.json", DIRECTIONS)}
    assert main(["extract", str(run.path), *flags]) == 0
    assert "replace" not in capsys.readouterr().out and (run.path / "score.json").is_file()
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 0
    assert "replace the earlier ones" in " ".join(capsys.readouterr().out.split())
    after = contents(run)
    del after[DIRECTIONS]
    assert after == before


def test_a_model_is_merged_once(run, tiny, flags, monkeypatch, capsys):
    command = ["abliterate", tiny, "--out", str(run.path), *flags[:2], "--merge", *CPU]
    left = run.path / "merged-0.partial"
    left.mkdir()  # what a killed merge leaves behind
    assert main(command) == 0
    assert "merged-0.partial" in capsys.readouterr().out.replace("\n", "")
    assert left.is_dir() and (run.path / "merged" / "model.safetensors").is_file()
    monkeypatch.setattr("inquisitor.export.save_merged", None)
    assert main(command) == 0
    assert "already" in capsys.readouterr().out


def test_a_model_with_several_chat_templates_can_be_merged(make, run):
    from conftest import TEMPLATE

    model = Model(make("llama"), device="cpu", dtype="float32")
    model.tokenizer.chat_template = {"default": TEMPLATE, "rag": TEMPLATE}
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    with run.merging() as folder:
        export.save_merged(model, edit, folder)
    assert (run.path / "merged" / "config.json").is_file()
    assert not list(run.path.glob("merged-*"))


CPU_00 = ["--device", "cpu", "--dtype", "float32"]


def test_directions_never_take_the_label_of_another_model(run, tiny, tmp_path, flags, monkeypatch):
    module = importlib.import_module("inquisitor.extract")
    real, other = module.extract, tmp_path / "other"

    def meanwhile(*args, **kwargs):
        found = real(*args, **kwargs)
        # A second terminal moves the folder away and abliterates again at the same path. Only
        # run.json is copied here, because Windows may not let go of the files that are open.
        command = ["abliterate", tiny, "--out", str(other), *flags[:2], "--strength", "2", *CPU_00]
        assert main(command) == 0
        shutil.copy(other / "run.json", run.path / "run.json")
        return found

    monkeypatch.setattr(module, "extract", meanwhile)
    main(["extract", str(run.path), *flags])

    assert load_directions(run.path).info["edit"] != Run(other).settings["edit"]


CPU_01 = ["--device", "cpu", "--dtype", "float32"]


def test_no_adapter_of_another_model_is_left(tiny, make, tmp_path, flags, offline):
    out, real = tmp_path / "run", files._replace

    def stop(path, write):
        real(path, write)
        if Path(path).name == "adapter_config.json":  # before run.json is completed
            raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(files, "_replace", stop)
        assert main(["abliterate", tiny, "--out", str(out), *flags[:2], *CPU_01]) == 130

    # gpt-oss gets no adapter, so nothing writes over the first model's one
    assert main(["abliterate", make("gpt-oss"), "--out", str(out), *flags[:2], *CPU_01]) == 0
    assert not (out / "adapter" / "adapter_model.safetensors").exists()


CPU_02 = ["--device", "cpu", "--dtype", "float32"]


def test_the_advice_to_add_the_original_can_be_followed(tiny, tmp_path, flags, offline, capsys):
    command = ["extract", str(tmp_path / "own"), "--model", tiny, *flags, *CPU_02]
    assert main(command) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "add --original" in said

    code = main([*command, "--original", tiny])

    assert code == 0 or "new folder" in said, capsys.readouterr().out


def test_other_prompts_are_not_reported_as_another_dtype(tiny, tmp_path, flags, offline, capsys):
    command = ["abliterate", tiny, "--out", str(tmp_path / "run"), "--device", "cpu"]
    # bfloat16 is what a GPU would have picked by itself
    assert main([*command, *flags[:2], "--dtype", "bfloat16"]) == 0
    fewer = tmp_path / "fewer.jsonl"
    lines = Path(flags[1]).read_text(encoding="utf-8").splitlines()[:12]
    fewer.write_text("\n".join(lines), encoding="utf-8")
    capsys.readouterr()

    assert main([*command, "--pairs", str(fewer)]) == 1  # no --dtype, and a CPU picks float32

    said = " ".join(capsys.readouterr().out.split())
    assert "set of prompts" in said and "--dtype" not in said, said


CPU_04 = ["--device", "cpu", "--dtype", "float32"]


def test_the_advice_after_a_changed_setting_can_be_followed(run, tiny, flags, capsys):
    assert main(["extract", str(run.path), *flags, "--system-prompt", "w9"]) == 1
    said = " ".join(capsys.readouterr().out.split())

    again = [
        "abliterate",
        tiny,
        "--out",
        str(run.path),
        *flags[:2],
        "--system-prompt",
        "w9",
        *CPU_04,
    ]
    assert main(again) == 1  # "Abliterate again" leads here
    assert "new folder" in said, said


def test_rounding_alone_keeps_the_measurements(run, flags, monkeypatch):
    apply = ["apply", str(run.path), "project", "out", "--measure", "--measure-prompts", "2"]
    assert main(apply) == 0
    real, rng = methods.METHODS["mean_diff"], torch.Generator().manual_seed(0)

    def rounded(harmful, harmless, k=1):
        found = real(harmful, harmless, k)
        return found + 1e-6 * torch.randn(found.shape, generator=rng)

    monkeypatch.setitem(methods.METHODS, "mean_diff", rounded)
    assert main(["extract", str(run.path), *flags]) == 0

    assert (run.path / "apply-project-out.json").is_file()


def test_the_same_prompt_file_by_another_route_keeps_the_scores(run, flags, tmp_path):
    (tmp_path / "data" / "sub").mkdir(parents=True)
    shutil.copy(flags[1], tmp_path / "data" / "pairs.jsonl")
    flags[1] = str(tmp_path / "data" / "pairs.jsonl")
    assert main(["extract", str(run.path), *flags, "--device", "cpu"]) == 0
    assert main(["score", str(run.path), "--tests", "held-out", "--device", "cpu"]) == 0

    # What "--pairs ../pairs.jsonl" gives when it is typed inside data/sub.
    flags[1] = str(tmp_path / "data" / "sub" / ".." / "pairs.jsonl")
    assert main(["extract", str(run.path), *flags, "--device", "cpu"]) == 0

    assert (run.path / "score.json").is_file()
