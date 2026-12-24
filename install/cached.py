"""Install, without the Hub, the models its cache holds whole that Splash serves, as the
desktop app does when it launches."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script: import its siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from . import models, paths

SUGGESTED = Path(__file__).with_name("suggested-models.tsv")


def suggested():
    by_repository = {}
    for line in SUGGESTED.read_text().splitlines():
        if line and not line.startswith("#"):
            model = line.split("\t", 1)[0]
            by_repository.setdefault(model.split(":")[0], []).append(model)
    return by_repository


def candidates(name, files, suggested_models):
    """The model IDs the repository's cached files may install as: one for
    each GGUF target held whole, else the repository itself."""
    from . import upstream

    def selects(model_id, target):
        """Whether model_id selects exactly target's files."""
        try:
            chosen = upstream.select_gguf(files, models.split_model_id(model_id)[1])
        except models.ModelError:
            return False
        return sorted(chosen[0]) == list(target.files)

    model = name.split("/")[1].lower().removesuffix("-gguf").split("-")
    targets = [(f"{name}:{t.name}", t) for t in upstream.folder_targets(files)]
    for target in upstream.root_targets(files):
        words = target.name.split("-")
        shared = os.path.commonprefix([[w.lower() for w in words], model])
        variant = "-".join(words[max(len(shared), 1) :])
        targets.append((f"{name}:{variant}" if variant else name, target))
    ids = []
    for own, target in targets:
        for model_id in (*suggested_models.get(name, ()), own):
            if selects(model_id, target):
                ids.append(model_id)
                break
    return ids or [name]


def present(link, **options):
    """Whether the files a start with options (assembly.reused) takes of the installation
    at link are on this Mac."""
    from . import assembly

    record = assembly.recorded(link)
    return record is not None and all(
        Path(entry["path"]).exists()
        for entry in assembly.reused(record, **options).values()
    )


def spellings(model, files):
    """The model IDs that select the same files: model, and the spelling that
    names its shared n-gram table (upstream.table_choice)."""
    from . import upstream

    variant = models.split_model_id(model)[1]
    with contextlib.suppress(models.ModelError):
        last = variant and upstream.select_gguf(files, variant)[0][-1]
        if last and last.startswith(upstream.SHARED_TABLES):
            return [model, model + upstream.table_ending(last)]
    return [model]


def install_cached(models_root):
    """Install, without the Hub, each model the cache holds whole that is not
    installed in models_root."""
    from . import hub, upstream

    suggested_models = suggested()
    for name in hub.cached_repositories():
        try:
            repository = hub.Repository.resolve(name)
        except (models.ModelError, OSError):
            continue
        for model in candidates(name, repository.files, suggested_models):
            try:
                selection = models.Selection.of(models_root, model)
                if any(
                    present(models.Selection.of(models_root, spelling).link)
                    for spelling in spellings(model, repository.files)
                ):
                    continue
                with contextlib.redirect_stdout(io.StringIO()):
                    upstream.prepare(selection)
            except (models.ModelError, OSError):
                pass  # the installer refuses it


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", type=Path, default=paths.MODELS)
    parser.add_argument(
        "--records",
        action="store_true",
        help="only bring the installations' records up to date, which takes "
        "a second, and install nothing",
    )
    parser.add_argument(
        "--first", metavar="MODEL", help="the model whose record comes first"
    )
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from . import upstream

    with contextlib.redirect_stdout(io.StringIO()):
        upstream.bring_records_current(args.models, args.first)
    if not args.records:
        from . import hub

        hub.remove_abandoned_downloads()
        install_cached(args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
