# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run folder: everything known about one model, and what each file in it came from."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from .edits import RefusalEdit
from .files import FORMAT, Directions, load_directions, move_into_place, read_json, write_json
from .model import DEFAULT_SYSTEM, Model
from .prompts import PromptSet
from .utils import InquisitorError, fingerprint

LOADING: dict[str, Any] = {
    "quantization": "none",
    "dtype": "auto",
    "device": "auto",
    "system_prompt": DEFAULT_SYSTEM,
}
TOOL = "inquisitor"  # marks a run.json as ours
ANOTHER = "Use the same again, or choose a new folder."
ADAPTER = ("adapter/adapter_model.safetensors", "adapter/adapter_config.json")
DIRECTIONS = "harmfulness.safetensors"
# Results about one set of directions. They are deleted when other directions replace it.
FROM_DIRECTIONS = (
    "score.json",
    *(f"switch-{on}-[0-9]*.safetensors" for on in ("abliterated", "original")),
    *(f"apply-{action}-{toward}{on}.json" for action in ("project", "steer")
      for toward in ("out", "in") for on in ("", "-original")),
)  # fmt: skip


def edit_id(
    model: Model, original: Model | None, strength: float | None, prompts: PromptSet | None
) -> str:
    """Names what a run folder's model is and how its refusal direction was found."""
    sources = [m and m.unedited_identity for m in (model, original)]
    used = prompts and (prompts.harmful, prompts.harmless)
    return fingerprint(FORMAT, sources, strength, used)


class Run:
    """The folder at ``path``, described by its ``run.json``.

    A folder is about one model for good, so nothing in it has to make way for
    another. The ``edit`` in ``run.json`` identifies the model, and every result
    carries that ID or the ID of the directions it is about.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.activations = self.path / "activations"

    # -- the folder ----------------------------------------------------------

    def check(self) -> None:
        """Refuse a place that is not a new or empty folder, nor one of ours."""
        for place in (self.path, *self.path.parents):
            if place.exists() and not place.is_dir():
                raise InquisitorError(f"{place} is a file. Choose a folder.")
        if self.path.is_dir() and not self._description() and any(self.path.iterdir()):
            raise InquisitorError(f"{self.path} already holds other files. Choose a new folder.")

    def _description(self) -> dict[str, Any] | None:
        """The contents of ``run.json``, or None if there is no such file or it is not ours."""
        path = self.path / "run.json"
        found = read_json(path) if path.is_file() else None
        return found if isinstance(found, dict) and found.get("tool") == TOOL else None

    @property
    def settings(self) -> dict[str, Any]:
        """The contents of ``run.json``. Raises unless the folder is ours and complete."""
        found = self._description()
        if found is None:
            raise InquisitorError(
                f"{self.path} is not a run folder. Start with: inquisitor abliterate"
            )
        if found.get("format") != FORMAT:
            raise InquisitorError(
                f"{self.path} was made by another version of Inquisitor. Use a new folder."
            )
        if found.get("unfinished"):
            raise InquisitorError(f"The first command in {self.path} did not finish. Run it again.")
        return found

    def refuse_another(self, new: dict[str, Any]) -> None:
        """Stop a command whose model is not the one in this folder, and say what differs."""
        found = self._description()
        if found is None or found.get("unfinished"):
            return
        old = self.settings
        if old["edit"] == new["edit"]:
            return
        if (old["strength"] is None) != (new["strength"] is None):
            made = "extract --model" if old["strength"] is None else "abliterate"
            raise InquisitorError(f"{self.path} was made by {made}. {ANOTHER}")
        names = {"model": "model", "original": "original model", "strength": "--strength"}
        differ = [name for key, name in names.items() if old[key] != new[key]]
        if differ[:2] == ["model", "original model"]:
            del differ[1]  # abliterate reads one model as both
        for key in ("quantization", "dtype", "system_prompt"):
            if old["loading"][key] != new["loading"][key]:
                differ.append("--" + key.replace("_", "-"))
        raise InquisitorError(
            f"{self.path} was made with another {' and '.join(differ) or 'set of prompts'}. "
            f"{ANOTHER}"
        )

    @contextmanager
    def describing(self, settings: dict[str, Any]) -> Iterator[Path]:
        """Write the files that describe the model. ``run.json`` comes last and completes them."""
        self.refuse_another(settings)
        ours = {"tool": TOOL, "format": FORMAT}
        if not self.describes(settings["edit"]):
            write_json(self.path / "run.json", {**ours, "unfinished": True})
            for name in (*ADAPTER, "refusal.safetensors", "abliteration.json"):
                (self.path / name).unlink(missing_ok=True)  # from a first command that stopped
        yield self.path
        write_json(self.path / "run.json", {**ours, **settings})

    def describes(self, edit: str) -> bool:
        """Whether this folder is about that model, even if some of its files are gone."""
        try:
            return self.settings["edit"] == edit
        except InquisitorError:
            return False

    def holds(self, edit: str) -> bool:
        """Whether this folder is about that model and has all of the files that describe it."""
        if not self.describes(edit):
            return False
        try:
            self.refusal()  # raises if it is missing or damaged
        except InquisitorError:
            return False
        files = ADAPTER if self.settings.get("adapter") else ()
        return all((self.path / name).is_file() for name in files)

    # -- the model -----------------------------------------------------------

    def commit_of(self, name: str) -> str | None:
        """The commit of a Hub model that this folder already uses, so that a rerun stays on it."""
        try:
            sources = (self.settings["model"], self.settings["original"])
        except InquisitorError:
            return None
        found = [s["version"] for s in sources if s and s["name"] == name]
        return found[0] if found and isinstance(found[0], str) else None

    def open(
        self,
        *,
        original: bool = False,
        device: str | None = None,
        trust_remote_code: bool = False,
    ) -> Model:
        """The model this folder describes, or the original it was made from."""
        settings = self.settings
        options = {**settings["loading"], "trust_remote_code": trust_remote_code}
        options["device"] = device or options["device"]
        source = settings["original"] if original else settings["model"]
        if source is None:
            raise InquisitorError(
                "This folder was made without --original, so leave out --on original."
            )
        edit = None
        if settings["strength"] is not None and not original:
            found = self.refusal()
            edit = RefusalEdit(found.vectors[:, 0], found.extra["strengths"])
        if isinstance(source["version"], str):
            options["revision"] = source["version"]
        model = Model(source["name"], edit=edit, **options)
        if model.version != source["version"]:
            raise InquisitorError(f"{model.name} has changed since this run was made. Start again.")
        return model

    @contextmanager
    def merging(self) -> Iterator[Path]:
        """A folder to write a merged model into. It becomes ``merged`` once it is complete."""
        partial = self.path / f"merged-{uuid4().hex[:8]}.partial"
        partial.mkdir()
        try:
            yield partial
            move_into_place(partial, self.path / "merged")
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise

    # -- results -------------------------------------------------------------

    def refusal(self) -> Directions | None:
        """The refusal direction, or None for a model whose original is not known."""
        if self.settings["original"] is None:
            return None
        return self._matching(load_directions(self.path / "refusal.safetensors"))

    def directions(self) -> Directions:
        """The extracted directions, checked against the model that the folder is about."""
        _ = self.settings  # a clearer error, if this is no run folder at all
        if not (self.path / DIRECTIONS).is_file():
            raise InquisitorError(f"No directions in {self.path} yet. Run inquisitor extract.")
        return self._matching(load_directions(self.path))

    def _matching(self, found: Directions) -> Directions:
        if found.info.get("edit") != self.settings["edit"]:
            raise InquisitorError("These directions belong to another model. Extract them again.")
        return found

    def save_directions(self, directions: Directions) -> bool:
        """Save directions, and return whether they took the place of others.

        What was found out about the others goes with them. Every result names
        its directions, so one that is left by a stop is refused when it is read.
        """
        path = self.path / DIRECTIONS
        self._matching(directions)  # the folder can have been made anew meanwhile
        replaced = path.is_file()
        with suppress(InquisitorError):  # damaged ones are replaced too
            if replaced and self._same(self.directions(), directions):
                return False
        directions.save(path)
        for name in FROM_DIRECTIONS:
            for old in self.path.glob(name):
                with suppress(OSError):
                    old.unlink()
        return replaced

    def _same(self, old: Directions, new: Directions) -> bool:
        """Whether directions were found in the same way, and differ by rounding at most.

        Another processor rounds differently, which is no reason to throw results
        away. The old ones stay, with the places where the prompts are now.
        """
        kept = Directions(old.vectors, old.layers, old.gap, old.extra, new.info)
        same = kept.identity == old.identity and old.vectors.shape == new.vectors.shape
        if not same or not torch.allclose(old.vectors, new.vectors, atol=1e-4):
            return False
        if old.info != new.info:
            kept.save(self.path / DIRECTIONS)
        return True

    def save_result(self, name: str, directions: Directions, result: dict[str, Any]) -> None:
        """Save what was found out about directions, unless others have taken their place."""
        if self.directions().identity != directions.identity:
            raise InquisitorError(f"{self.path} has other directions by now. Nothing was saved.")
        ids = {"edit": directions.info["edit"], "directions": directions.identity}
        write_json(self.path / name, {**ids, **result})

    def scores(self, directions: Directions) -> dict[str, Any]:
        if not (self.path / "score.json").is_file():
            raise InquisitorError(f"No scores in {self.path} yet. Run inquisitor score.")
        found = read_json(self.path / "score.json")
        if found.get("directions") != directions.identity:
            raise InquisitorError("These scores belong to other directions. Score them again.")
        return found


def describe(model: Model | None) -> dict[str, Any] | None:
    """What it takes to load exactly this model again."""
    return model and {"name": model.name, "version": model.version}
