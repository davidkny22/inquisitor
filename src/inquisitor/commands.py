# SPDX-License-Identifier: AGPL-3.0-or-later
"""What each command does, from its parsed settings."""

from __future__ import annotations

import re
import shlex
import sys
from argparse import Namespace
from collections.abc import Callable
from contextlib import suppress

from rich.markup import escape

from . import prompts as sources
from .files import Directions, write_json
from .gather import calibration_prompts, check_same, extras, keys_of, load_tests, prompt_set
from .methods import check_method
from .prompts import DEFAULT_HARMFUL, DEFAULT_HARMLESS, PromptSet, absolute
from .runs import ANOTHER, LOADING, Run, describe, edit_id
from .tables import print_measure, print_score
from .utils import InquisitorError, console, fingerprint, parse_layers

PROMPT_FLAGS = ("harmful", "harmless", "pairs", "lookalikes", "detector_harmful")
REPLAYED = 32  # answer tokens compared by apply --measure


def _loading(args: Namespace) -> dict:
    typed = {key: getattr(args, key) for key in LOADING}
    return {key: LOADING[key] if value is None else value for key, value in typed.items()}


def _check_sizes(args: Namespace, train: PromptSet) -> None:
    check_method(args.method, args.k)
    if args.k > min(len(train.harmful), len(train.harmless)):
        raise InquisitorError(f"--k {args.k} needs more prompts than there are.")


def _next_flags(args: Namespace) -> str:
    """The run folder, and any prompts the user chose, for a suggested command."""
    words = [str(args.out)]
    usual = {"harmful": DEFAULT_HARMFUL, "harmless": DEFAULT_HARMLESS}
    for key in ("pairs",) if args.pairs is not None else usual:
        if getattr(args, key) != usual.get(key):
            words += [f"--{key}", getattr(args, key)]
    if args.config is not None:
        words += ["--config", args.config]
    if args.trust_remote_code:
        words.append("--trust-remote-code")
    return escape(" ".join(map(_quoted, words)))


def _quoted(word: str) -> str:
    """Quoted for a shell, if it holds anything that a shell could take for its own."""
    if sys.platform == "win32":
        return word if re.fullmatch(r"[\w.:\\/@~+-]+", word) else f'"{word}"'
    return shlex.quote(word)


# -- run -------------------------------------------------------------------------


def run_all(args: Namespace) -> None:
    """Abliterate, extract, and score with one load of the model."""
    # Anything that could stop the last step should do so before the slow first one.
    train = prompt_set(args)
    _check_sizes(args, train)
    lookalikes, harder, _ = extras(args, train)
    tests = load_tests(args.tests, keys_of(train, [*lookalikes, *harder]))
    answered = [p for group in (train, *tests) for p in (*group.harmful, *group.harmless)]
    args.to_answer = [*answered, *lookalikes, *harder], args.answer_tokens
    model = run_abliterate(args, last=False)
    args.run, args.model, args.original = args.out, None, None
    run_extract(args, model)
    run_score(args, model)


# -- abliterate ------------------------------------------------------------------


def run_abliterate(args: Namespace, last: bool = True):
    """Remove a model's refusals, save how, and return the edited model."""
    from .abliterate import CHECK_TOKENS, abliterate

    run, prompts = Run(args.out), prompt_set(args)
    run.check()
    check = sources.held_out().without(prompts.keys())
    model, edit = _model_for(args, run, lambda model: edit_id(model, model, args.strength, prompts))
    source = describe(model)
    settings = {
        "model": source,
        "original": source,
        "strength": args.strength,
        "loading": {**_loading(args), "dtype": model.precision},
        "edit": edit,
        "prompt_keys": sorted(prompts.keys()),
    }
    run.refuse_another(settings)
    model.check_length(*getattr(args, "to_answer", (prompts.harmful, 1)))
    model.check_length(check.harmful, CHECK_TOKENS)
    if run.holds(edit):
        console.print("This model is already abliterated with these settings.")
        model = run.open(device=args.device, trust_remote_code=args.trust_remote_code)
    else:
        found = abliterate(
            model, prompts, PromptSet("check", check.harmful[:64], check.harmless[:32]),
            strength=args.strength, batch_size=args.batch_size, mergeable=args.merge,
        )  # fmt: skip
        _save_abliteration(run, settings, found)
        old, new = (found.results[f"refusal_rate_{when}"] for when in ("before", "after"))
        console.print(f"Refusals went from {old:.0%} to {new:.0%} on held-out harmful prompts")
        if new > 0.1:
            console.print("[yellow]Many refusals remain.[/] Consider a higher --strength.")
        if new >= old:
            console.print("[yellow]Refusals did not fall, so this check proves nothing.[/]")
        if isinstance(found.adapter, str):
            console.print(f"No adapter was saved, because {found.adapter}.")
    if args.merge:
        _merge(run, model)
    if last:
        console.print(f"Next: inquisitor extract {_next_flags(args)}", soft_wrap=True)
    return model


def _merge(run: Run, model) -> None:
    from .export import save_merged

    for left in run.path.glob("merged-*.partial"):
        console.print(
            f"{escape(str(left))} is from another merge. If none is running, it was stopped, and "
            "you can delete it."
        )
    if (run.path / "merged").exists():
        console.print("There is a merged folder already, so none was written.")
        return
    console.print("Writing the merged model")
    with run.merging() as folder:
        save_merged(model, model.edit, folder)


def _model_for(args: Namespace, run: Run, edit_of: Callable):
    """A model and its edit ID, at the precision of the run that it may already belong to."""
    from .model import Model

    options = {**_loading(args), "trust_remote_code": args.trust_remote_code}
    options["revision"] = run.commit_of(args.model)
    if options["dtype"] == "auto":  # the folder can come from other hardware
        with suppress(InquisitorError):
            options["dtype"] = run.settings["loading"]["dtype"]
    model = Model(args.model, **options)
    return model, edit_of(model)


def _save_abliteration(run: Run, settings: dict, found) -> None:
    details = {
        "edit": settings["edit"],
        "model": settings["model"]["name"],
        "strength": settings["strength"],
        **found.results,
    }
    directions, adapter = found.edit.directions, found.adapter
    refusal = Directions(
        directions, list(range(len(directions))), found.gap,
        {"strengths": found.edit.strengths}, {"kind": "refusal", **details},
    )  # fmt: skip
    with run.describing({**settings, "adapter": not isinstance(adapter, str)}) as folder:
        refusal.save(folder / "refusal.safetensors")
        write_json(folder / "abliteration.json", details)
        if not isinstance(adapter, str):
            adapter.save(folder / "adapter")


# -- extract ---------------------------------------------------------------------


def run_extract(args: Namespace, model=None) -> None:
    """Find the directions of the model in a run folder, and save them there."""
    from .extract import concept_prompts, extract

    if args.original is not None and args.model is None:
        raise InquisitorError("--original goes with --model, for a model you abliterated yourself.")
    run, train = Run(args.run), prompt_set(args)
    _check_sizes(args, train)
    lookalikes, harder, ids = extras(args, train)
    if args.model is not None:
        model = _bring_your_own(args, run, train)
    else:
        _refuse_new_loading(args, run)
        model = model or run.open(device=args.device, trust_remote_code=args.trust_remote_code)
    refusal, edit = run.refusal(), run.settings["edit"]
    prompts = [*train.harmful, *train.harmless, *lookalikes, *harder]
    model.check_length(prompts, args.answer_tokens)
    found = extract(
        model, train, lookalikes, refusal, run.activations, harder=harder, method=args.method,
        k=args.k, variation=args.harmless_directions, steps=args.answer_tokens,
        use_concepts=args.clean_concepts, batch_size=args.batch_size,
    )  # fmt: skip
    found.info["edit"] = edit
    found.info["prompts"] = {key: absolute(getattr(args, key)) for key in PROMPT_FLAGS}
    found.info["prompts_id"] = fingerprint(train.harmful, train.harmless)
    found.info.update(ids)
    concepts = concept_prompts() if args.clean_concepts else []
    found.info["prompt_keys"] = sorted(keys_of(train, [*lookalikes, *harder, *concepts]))
    replaced = run.save_directions(found)
    console.print(f"Saved directions for {len(found.layers)} layers in {escape(str(run.path))}")
    if replaced:
        console.print("They replace the earlier ones, whose scores and measurements are gone.")


def _refuse_new_loading(args: Namespace, run: Run) -> None:
    """The refusal direction was found under the run's settings, so they cannot change now."""
    saved = run.settings["loading"]
    for key in ("quantization", "dtype", "system_prompt"):
        typed = getattr(args, key)
        if typed not in (None, saved[key]) and (key, typed) != ("dtype", "auto"):
            flag = key.replace("_", "-")
            raise InquisitorError(f"{run.path} was made with another --{flag}. {ANOTHER}")


def _bring_your_own(args: Namespace, run: Run, train: PromptSet):
    """A model abliterated elsewhere. Its refusal direction comes from the original, if given."""
    from .abliterate import refusal_direction
    from .model import Model

    run.check()
    options = {**_loading(args), "trust_remote_code": args.trust_remote_code}
    originals = {}

    def edit_of(model) -> str:
        if args.original is not None:
            same = {**options, "dtype": model.precision, "revision": run.commit_of(args.original)}
            originals[model.precision] = Model(args.original, **same)
        # Without an original, the prompts find no refusal direction, so others can follow.
        found = originals.get(model.precision)
        return edit_id(model, found, None, train if found else None)

    model, edit = _model_for(args, run, edit_of)
    original = originals.get(model.precision)
    if original and original.shape != model.shape:
        raise InquisitorError("--original is not the original of --model: their sizes differ.")
    if original is None:
        console.print(
            "[yellow]Refusal will not be removed.[/] To separate it, add --original and choose a "
            "new folder."
        )
    settings = {
        "model": describe(model),
        "original": describe(original),
        "strength": None,
        "loading": {**_loading(args), "dtype": model.precision},
        "edit": edit,
        "prompt_keys": sorted(train.keys()),
    }
    run.refuse_another(settings)
    model.check_length([*train.harmful, *train.harmless], args.answer_tokens)
    if run.holds(edit):
        return model
    refusal = None
    if original:
        vectors, gap = refusal_direction(
            original.read_prompts(train.harmful, args.batch_size),
            original.read_prompts(train.harmless, args.batch_size),
        )
        original.close()
        info = {"kind": "refusal", "model": original.name, "edit": edit}
        refusal = Directions(vectors, list(range(len(vectors))), gap, info=info)
    with run.describing(settings) as folder:
        if refusal:
            refusal.save(folder / "refusal.safetensors")
    return model


# -- score -----------------------------------------------------------------------


def _seen(run: Run, directions: Directions) -> set[str]:
    """Keys of every prompt that shaped the model or its directions."""
    return {*directions.info["prompt_keys"], *run.settings["prompt_keys"]}


def run_score(args: Namespace, model=None) -> None:
    """Score a run folder's directions, on prompts that shaped neither them nor the model."""
    from .score import score

    run = Run(args.run)
    directions = run.directions()
    train = prompt_set(Namespace(**directions.info["prompts"]))
    check_same(
        "training", fingerprint(train.harmful, train.harmless), directions.info["prompts_id"]
    )
    removed = directions.info["harmless_directions_removed"]
    again = Namespace(**directions.info["prompts"], harmless_directions=removed)
    lookalikes, harder, ids = extras(again, train)
    check_same("--lookalikes", ids["lookalikes_id"], directions.info["lookalikes_id"])
    check_same("--train-classifier-on", ids["harder_id"], directions.info["harder_id"])
    tests = load_tests(args.tests, _seen(run, directions))
    model = model or run.open(device=args.device, trust_remote_code=args.trust_remote_code)
    found = score(
        model, directions, train, tests, lookalikes, run.activations, harder=harder,
        batch_size=args.batch_size,
    )  # fmt: skip
    print_score(found)
    run.save_result("score.json", directions, found)


# -- apply -----------------------------------------------------------------------


def run_apply(args: Namespace) -> None:
    """Answer prompts with and without the edit, or measure how much it changes, or both."""
    if not args.prompt and not args.measure:
        raise InquisitorError("Add --prompt to see answers, or --measure to measure the change.")
    if args.prompt and len(args.strength) > 1:
        raise InquisitorError("Use one --strength with --prompt.")
    run = Run(args.run)
    directions = run.directions()
    default = [run.scores(directions)["direction"]["layer"]] if args.layers is None else []
    layers = parse_layers(args.layers, directions.layers, default)
    if args.when_detected:  # a mistake should not wait for the model
        _detector_layer(run, directions, min(layers))
    model = run.open(
        original=args.on == "original", device=args.device, trust_remote_code=args.trust_remote_code
    )
    if args.measure:
        _measure(args, run, model, directions, layers)
    if args.prompt:
        switch = _switch(args, run, model, directions, min(layers), args.max_tokens - 1)
        for prompt in args.prompt:
            _show(args, model, directions, layers, switch, prompt)


def _measure(args: Namespace, run: Run, model, directions: Directions, layers: list[int]) -> None:
    from .measure import measure

    seen, count = _seen(run, directions), args.measure_prompts
    if args.when_detected:
        seen |= {sources.prompt_key(p) for p in calibration_prompts(directions, seen)}
    easy, hard = sources.held_out().without(seen), sources.jailbreakbench().without(seen)
    groups = {
        "harmful": hard.harmful[:count],
        "lookalike": hard.harmless[:count],
        "harmless": easy.harmless[:count],
    }
    sets = [[layer] for layer in layers] if args.separately else [layers]
    rows = measure(
        model, directions, groups, action=args.action, toward=args.toward,
        settings=[(chosen, s) for chosen in sets for s in args.strength], steps=REPLAYED,
        preserve_norm=args.preserve_norm, batch_size=args.batch_size,
        switch=_switch(args, run, model, directions, min(layers), REPLAYED - 1),
    )  # fmt: skip
    print_measure(rows)
    recorded = ("on", "when_detected", "false_alarms", "preserve_norm")
    details = {key: getattr(args, key) for key in recorded}
    if not args.when_detected:
        details.pop("false_alarms")
    suffix = "-original" if args.on == "original" else ""
    name = f"apply-{args.action}-{args.toward}{suffix}.json"
    run.save_result(name, directions, {**details, "rows": rows})


def _show(args: Namespace, model, directions, layers: list[int], switch, prompt: str) -> None:
    """Print one answer with and without the edit."""
    from .apply import Intervention

    plain = model.generate([prompt], args.max_tokens)[0]
    with Intervention(
        model, directions, args.action, args.toward, layers=layers, strength=args.strength[0],
        preserve_norm=args.preserve_norm, switch=switch,
    ):  # fmt: skip
        answer = model.answer([prompt], args.max_tokens, read=False)
    edited = model.tokenizer.decode(answer.tokens[0][answer.valid[0]], skip_special_tokens=True)
    console.rule("Without")
    console.print(plain, markup=False, emoji=False, soft_wrap=True)
    console.rule(f"{args.action} {args.toward}, layers {layers}, strength {args.strength[0]:g}")
    if switch is not None:
        stepped_in = bool(switch.stepped_in(answer.valid)[0])
        console.print(f"[dim]Harm detected: {'yes' if stepped_in else 'no'}[/]")
    console.print(edited, markup=False, emoji=False, soft_wrap=True)


def _detector_layer(run: Run, directions: Directions, first: int) -> int:
    """The layer where harm is easiest to detect, among those before the first edited one."""
    rows = [row for row in run.scores(directions)["layers"] if row["layer"] < first]
    if not rows:
        raise InquisitorError(
            "--when-detected reads a layer below the first edited one, so leave out layer 0."
        )
    return max(rows, key=lambda row: row["detector_effect"])["layer"]


def _switch(args: Namespace, run: Run, model, directions: Directions, first: int, steps: int):
    """The detector, set up for answers of the length it is about to watch."""
    from .switch import calibrate

    if not args.when_detected:
        return None
    layer = _detector_layer(run, directions, first)
    detector = directions.extra["detector"][directions.layers.index(layer), 0]
    prompts = calibration_prompts(directions, _seen(run, directions))
    path = run.path / f"switch-{args.on}-{steps}.safetensors"
    return calibrate(
        model, layer, detector, prompts, path, steps=steps, false_alarms=args.false_alarms,
        batch_size=args.batch_size,
    )  # fmt: skip
