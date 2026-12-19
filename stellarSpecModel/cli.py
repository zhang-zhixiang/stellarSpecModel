"""Command line interface: ``ssm`` or ``python -m stellarSpecModel.cli``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config
from .download import (
    TaskQueue,
    build_grid,
    default_save_dir,
    describe_source,
    download_grid,
    export_aria2,
    get_source,
    list_sources,
)
from .excepts import ArchiveError, SelectionError, UnknownArchiveError


# ---------------------------------------------------------------------------
# argument parsers
# ---------------------------------------------------------------------------
def _range(text: str) -> tuple[float, float]:
    for sep in (":", ".."):
        if sep in text:
            low, high = text.split(sep, 1)
            return float(low), float(high)
    value = float(text)
    return value, value


def _resample(text: str | None) -> dict | None:
    if not text:
        return None
    if ":" not in text:
        raise argparse.ArgumentTypeError(
            "resample must look like 'log:1e-4', 'linear:1.0', or 'R:50000'"
        )
    method, step = text.split(":", 1)
    if method.lower() == "r":
        return {"R": float(step)}
    return {"method": method, "step": float(step)}


def _resolution(text: str | None) -> int | str | None:
    if text is None:
        return None
    s = text.strip()
    if s.isdigit():
        return int(s)
    return s


def _dtype(text: str) -> str:
    import numpy as np

    try:
        dt = np.dtype(text)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid dtype {text!r}: {exc}") from exc
    if dt.kind != "f":
        raise argparse.ArgumentTypeError(
            f"dtype must be a floating-point type (e.g. float32, float64), got {text!r}"
        )
    return dt.name


def _meta_dict(meta) -> dict:
    return {
        "name": meta.name,
        "display_name": meta.display_name,
        "homepage": meta.homepage,
        "citations": list(meta.citations),
        "wave_frame": meta.wave_frame,
        "wave_air_threshold_aa": meta.wave_air_threshold_aa,
        "wave_frame_note": meta.wave_frame_note,
        "flux_quantity": meta.flux_quantity,
        "raw_flux_units": meta.raw_flux_units,
        "flux_units": meta.flux_units,
        "wavelength_units": meta.wavelength_units,
        "abundance_scale": meta.abundance_scale,
        "coverage": list(meta.coverage) if meta.coverage else None,
        "resolutions": {str(k): v for k, v in meta.resolutions.items()},
        "default_resolution": meta.default_resolution,
        "param_info": dict(meta.param_info),
    }


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------
def cmd_sources(args) -> int:
    metas = list_sources()
    if args.json:
        print(json.dumps([_meta_dict(m) for m in metas], indent=2, ensure_ascii=False))
        return 0
    print(f"{'source':<14} {'default R':<12} {'wave_frame':<10} {'flux_units':<15} description")
    print("-" * 96)
    for m in metas:
        print(
            f"{m.name:<14} {str(m.default_resolution):<12} {m.wave_frame:<10} "
            f"{m.flux_units:<15} {m.display_name}"
        )
    return 0


def cmd_describe(args) -> int:
    meta = describe_source(args.source)
    if args.json:
        print(json.dumps(_meta_dict(meta), indent=2, ensure_ascii=False))
        return 0
    print(f"{meta.display_name}  [{meta.name}]")
    print("=" * 78)
    print(f"homepage       : {meta.homepage}")
    print(f"citations      : {'; '.join(meta.citations)}")
    print(f"wave_frame     : {meta.wave_frame} ({meta.wave_frame_note})")
    print(f"wavelength     : {meta.coverage[0]:g} - {meta.coverage[1]:g} {meta.wavelength_units}"
          if meta.coverage else f"wavelength     : {meta.wavelength_units}")
    print(f"flux_units     : {meta.flux_units}  [{meta.raw_flux_units}]")
    tiers = ", ".join(f"{r} ({tag})" for r, tag in sorted(meta.resolutions.items()))
    print(f"resolutions    : {tiers}  [default: {meta.default_resolution}]")
    print()
    print("Parameter ranges:")
    for k, desc in meta.param_info.items():
        print(f"  {k:<12} {desc}")
    return 0


def cmd_download(args) -> int:
    summary = download_grid(
        args.source,
        args.save_dir,
        teff=args.teff,
        logg=args.logg,
        mh=args.mh,
        alpha=args.alpha,
        cm=args.cm,
        vmicro=args.vmicro,
        resolution=args.resolution,
        grid_family=args.grid_family,
        wave_range=args.wave_range,
        resample=args.resample,
        keep_raw=args.keep_raw,
        build_hdf5=args.build_h5 if args.build_h5 else False,
        register=args.register,
        workers=args.workers,
        proxy=args.proxy,
        retries=args.retries,
        refresh_index=args.refresh,
        allow_full=args.allow_full,
        dry_run=args.dry_run,
        progress=not args.json,
    )
    payload = {
        "source": summary.source,
        "resolution": summary.resolution,
        "save_dir": str(summary.save_dir),
        "total": summary.total,
        "done": summary.done,
        "failed": summary.failed,
        "pending": summary.pending,
        "skipped": summary.skipped,
        "interrupted": summary.interrupted,
        "hdf5_path": str(summary.hdf5_path) if summary.hdf5_path else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        mode = "[DRY-RUN] " if args.dry_run else ""
        print(
            f"{mode}{summary.source} ({summary.resolution}) -> {summary.save_dir}\n"
            f"  total={summary.total}, done={summary.done}, skipped={summary.skipped}, "
            f"pending={summary.pending}, failed={summary.failed}"
        )
        if summary.hdf5_path:
            print(f"  hdf5={summary.hdf5_path}")
        if summary.failed:
            print("  Tip: re-run the same command to retry failed tasks, or run 'ssm export-aria2'.")
    return 0 if (summary.failed == 0 and not summary.interrupted) else 1


def _resolve_save_dir(value: str, resolution: int | str | None = None) -> Path:
    """Resolve a download directory from an explicit path or a source name.

    When ``value`` is a source name (e.g. ``phoenix``), resolves under
    ``<config.download_PATH>/<source>/<resolution>`` (falling back cleanly to
    legacy ``<config.download_PATH>/<source>`` or the single existing resolution
    subdirectory if unambiguous).
    """
    p = Path(value).expanduser()
    if p.exists() or "/" in value or "\\" in value or value.startswith("."):
        return p.resolve()
    try:
        src = get_source(value)
    except UnknownArchiveError:
        return p.resolve()

    if resolution is not None:
        return default_save_dir(src.meta.name, src.select_resolution(resolution))

    # 1) Default resolution subdir
    default_res_dir = default_save_dir(src.meta.name, src.select_resolution(None))
    if (default_res_dir / "download_state.sqlite3").is_file():
        return default_res_dir

    # 2) Legacy flat <download_PATH>/<source> layout (backward compatibility)
    legacy_dir = default_save_dir(src.meta.name)
    if (legacy_dir / "download_state.sqlite3").is_file():
        return legacy_dir

    # 3) Any single existing resolution subdir under <download_PATH>/<source>/
    if legacy_dir.is_dir():
        found = sorted(
            d for d in legacy_dir.iterdir()
            if d.is_dir() and (d / "download_state.sqlite3").is_file()
        )
        if len(found) == 1:
            return found[0].resolve()
        if len(found) > 1:
            names = ", ".join(d.name for d in found)
            raise SelectionError(
                f"Multiple downloaded resolutions found for {src.meta.name!r}: {names}. "
                f"Pass --resolution <tier> or an explicit directory path."
            )

    return default_res_dir


def cmd_status(args) -> int:
    save_dir = _resolve_save_dir(args.save_dir, resolution=args.resolution)
    db = save_dir / "download_state.sqlite3"
    if not db.is_file():
        raise ArchiveError(f"No download state database found at {db}")
    with TaskQueue(db) as queue:
        meta = queue.get_meta()
        counts = queue.summary()
        failed = queue.get_failed(limit=args.show_failed)
    if args.json:
        print(
            json.dumps(
                {
                    "meta": meta,
                    "counts": counts,
                    "failed": [
                        {"task_id": r.task_id, "retries": r.retries, "error": r.error}
                        for r in failed
                    ],
                },
                indent=2,
            )
        )
        return 0
    print(f"source     : {meta.get('source', '-')} ({meta.get('resolution', '-')})")
    print(f"wave_frame : {meta.get('wave_frame', '-')} | flux_units: {meta.get('flux_units', '-')}")
    print(
        f"tasks      : total={counts['total']} done={counts['done']} "
        f"pending={counts['pending']} downloading={counts['downloading']} failed={counts['failed']}"
    )
    if failed:
        print("\nRecent failures:")
        for rec in failed:
            print(f"  - {rec.task_id} (retries={rec.retries}): {rec.error}")
    return 0


def cmd_export_aria2(args) -> int:
    out = export_aria2(
        _resolve_save_dir(args.save_dir, resolution=args.resolution),
        output=args.output,
        include_failed=not args.pending_only,
        proxy=args.proxy,
    )
    if args.json:
        print(json.dumps({"output": str(out)}))
    else:
        print(f"Exported aria2c manifest to: {out}")
        print(f"Run: aria2c -i {out} -c -j 4")
    return 0


def cmd_build(args) -> int:
    out = build_grid(
        _resolve_save_dir(args.save_dir, resolution=args.resolution),
        args.output,
        register=args.register,
        model_id=args.model_id,
        overwrite=args.overwrite,
        wave_range=args.wave_range,
        resample=args.resample,
        dtype=args.dtype,
        workers=args.workers,
        compression=args.compression,
        compression_level=args.compression_level,
        progress=not args.json,
    )
    if args.json:
        print(json.dumps({"hdf5_path": str(out)}))
    else:
        print(f"Built SpecGrid HDF5: {out}")
    return 0


def cmd_list(args) -> int:
    from .specmodel import SpecModel
    SpecModel.list_models(kind=args.kind)
    return 0


def cmd_register(args) -> int:
    from . import registry

    reg = registry.get_registry()
    if args.scan:
        ids = reg.scan_default_dirs()
        if args.json:
            print(json.dumps({"registered": ids}, indent=2))
        else:
            print(f"Scanned default directories; registered/updated {len(ids)} model(s): {', '.join(ids) or '(none)'}")
        return 0

    if not args.path:
        raise SelectionError("Provide an HDF5 file/directory path, or pass --scan.")

    target = Path(args.path).expanduser().resolve()
    if target.is_dir():
        if args.model_id:
            raise SelectionError("--model-id can only be used when registering a single HDF5 file.")
        if args.copy:
            candidates = sorted(list(target.rglob("*.h5")) + list(target.rglob("*.hdf5")))
            ids = []
            for h5_file in candidates:
                try:
                    rec = reg.register_h5(h5_file, copy_to_grid_dir=True, overwrite=args.overwrite)
                    ids.append(rec["id"])
                except ValueError:
                    continue
        else:
            ids = reg.scan(target, store_dir=True)
        if args.json:
            print(json.dumps({"registered": ids}, indent=2))
        else:
            print(f"Registered {len(ids)} model(s) from {target}: {', '.join(ids) or '(none)'}")
        return 0

    rec = reg.register_h5(
        target,
        model_id=args.model_id,
        copy_to_grid_dir=args.copy,
        overwrite=args.overwrite,
    )
    if args.json:
        print(json.dumps(rec, indent=2, default=str))
    else:
        resolved_path = reg.get_absolute_path(rec["id"])
        meta = rec.get("metadata") or {}
        print(f"Registered model '{rec['id']}' -> {resolved_path}")
        if meta:
            print(
                f"  shape={meta.get('shape')} wave_range={meta.get('wave_range')} "
                f"wave_frame={meta.get('wave_frame', '-')} flux_units={meta.get('flux_units', '-')}"
            )
    return 0


def _format_axis_values(vals, *, full: bool = False, max_items: int = 16) -> str:
    arr = [float(v) for v in vals]
    fmt = lambda x: f"{x:g}"
    if full or len(arr) <= max_items:
        return "[" + ", ".join(fmt(x) for x in arr) + "]"
    head = ", ".join(fmt(x) for x in arr[:4])
    tail = ", ".join(fmt(x) for x in arr[-3:])
    return f"[{head}, ..., {tail}]"


def cmd_remove(args) -> int:
    from . import registry

    reg = registry.get_registry()
    if not reg.exists(args.model_id):
        raise SelectionError(f"Model '{args.model_id}' not found in registry.")

    record = reg.get(args.model_id)
    file_path = reg.get_absolute_path(args.model_id)
    is_alias = record.get("kind") == "alias"
    file_existed = bool(
        args.delete_file
        and not is_alias
        and file_path is not None
        and file_path.is_file()
    )

    reg.remove(args.model_id, delete_file=args.delete_file)
    file_deleted = bool(
        file_existed and file_path is not None and not file_path.exists()
    )
    removed_file = str(file_path) if file_deleted else None
    payload = {
        "id": args.model_id,
        "kind": record.get("kind"),
        "delete_file": bool(args.delete_file),
        "file": str(file_path) if file_path is not None else None,
        "file_deleted": file_deleted,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"Removed model '{args.model_id}' from registry.")
        if removed_file:
            print(f"Deleted grid file: {removed_file}")
        elif args.delete_file and not is_alias and file_path is not None:
            print(f"Grid file not deleted (not found): {file_path}")
        elif args.delete_file and is_alias:
            print("Alias removed; no grid file was deleted.")
    return 0


def cmd_info(args) -> int:
    from .specmodel import SpecModel
    with SpecModel.get(args.model_id, lazy=True) as model:
        grid = model.grid
        meta = dict(model.metadata)
        axis_names = list(grid.axis_names)
        axes_dict = {name: [float(v) for v in grid.axes[name]] for name in axis_names}
        axes_range = {
            name: [vals[0], vals[-1]] for name, vals in axes_dict.items() if vals
        }
        wave_range = (
            [float(grid.wave[0]), float(grid.wave[-1])] if grid.n_wave > 0 else []
        )

        if args.json:
            payload = dict(meta)
            payload["axis_names"] = axis_names
            payload["shape"] = [int(d) for d in grid.shape]
            payload["n_wave"] = int(grid.n_wave)
            payload["wave_range"] = wave_range
            payload["axes_range"] = axes_range
            payload["axes"] = axes_dict
            print(json.dumps(payload, indent=2, default=str))
            return 0

        for key in sorted(meta):
            if key in ("axes_range", "wave_range"):
                continue
            print(f"{key:<22}: {meta[key]}")

        print(f"{'axis_names':<22}: {tuple(axis_names)}")
        print(f"{'shape':<22}: {tuple(grid.shape)}")
        print(f"{'n_wave':<22}: {grid.n_wave}")
        if wave_range:
            print(
                f"{'wave_range':<22}: [{wave_range[0]:g}, {wave_range[1]:g}] "
                f"{model.wavelength_units} ({model.wave_frame}, {meta.get('wave_sampling', 'unknown')})"
            )

        print("\nAxes:")
        full_axes = bool(getattr(args, "full_axes", False))
        for name in axis_names:
            vals = axes_dict[name]
            rng = f"[{vals[0]:g} .. {vals[-1]:g}]" if vals else "[]"
            preview = _format_axis_values(vals, full=full_axes)
            print(f"  {name:<10} ({len(vals):>3d} pts)  {rng:<18}  {preview}")
    return 0


def _introspect_cli(parser: argparse.ArgumentParser) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Collect subcommand names, per-command option flags, and source names from ``parser``."""
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    cmd_opts: dict[str, list[str]] = {}
    commands: list[str] = []
    seen_parsers: set[int] = set()
    for name, subparser in sub_action.choices.items():
        if id(subparser) in seen_parsers:
            continue
        seen_parsers.add(id(subparser))
        commands.append(name)
        opts: list[str] = []
        for action in subparser._actions:
            for opt in action.option_strings:
                if opt not in opts:
                    opts.append(opt)
        cmd_opts[name] = opts
    sources = [m.name for m in list_sources()]
    return commands, cmd_opts, sources


def generate_completion(shell: str, parser: argparse.ArgumentParser | None = None) -> str:
    """Generate a zero-dependency bash or zsh completion script for ``ssm``."""
    parser = parser or build_parser()
    commands, cmd_opts, sources = _introspect_cli(parser)
    cmds_str = " ".join(commands)
    srcs_str = " ".join(sources)
    res_str = "A1 R10000 HiRes 500 1000 2000 5000 10000 20000 50000 100000 300000"

    if shell == "bash":
        cases = []
        for cmd in commands:
            opts_str = " ".join(cmd_opts[cmd])
            if cmd == "describe":
                cases.append(
                    f'        describe)\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    f'            elif [[ ${{COMP_CWORD}} -eq 2 ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{srcs_str}" -- "${{cur}}") )\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd == "download":
                cases.append(
                    f'        download)\n'
                    f'            case "${{prev}}" in\n'
                    f'                --grid-family)\n'
                    f'                    COMPREPLY=( $(compgen -W "ns nsc" -- "${{cur}}") ); return 0 ;;\n'
                    f'                -R|--resolution)\n'
                    f'                    COMPREPLY=( $(compgen -W "{res_str}" -- "${{cur}}") ); return 0 ;;\n'
                    f'                --build-h5)\n'
                    f'                    COMPREPLY=( $(compgen -f -- "${{cur}}") ); return 0 ;;\n'
                    f'            esac\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    f'            elif [[ ${{COMP_CWORD}} -eq 2 ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{srcs_str}" -- "${{cur}}") )\n'
                    f'            elif [[ ${{COMP_CWORD}} -eq 3 ]]; then\n'
                    f'                COMPREPLY=( $(compgen -d -- "${{cur}}") )\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd in ("status", "export-aria2", "build"):
                cases.append(
                    f'        {cmd})\n'
                    f'            case "${{prev}}" in\n'
                    f'                -R|--resolution)\n'
                    f'                    COMPREPLY=( $(compgen -W "{res_str}" -- "${{cur}}") ); return 0 ;;\n'
                    f'                -o|--output)\n'
                    f'                    COMPREPLY=( $(compgen -f -- "${{cur}}") ); return 0 ;;\n'
                    f'            esac\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    f'            elif [[ ${{COMP_CWORD}} -eq 2 ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{srcs_str}" -- "${{cur}}") $(compgen -d -- "${{cur}}") )\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd == "register":
                cases.append(
                    '        register)\n'
                    '            if [[ "${cur}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    '            elif [[ ${COMP_CWORD} -eq 2 ]]; then\n'
                    '                COMPREPLY=( $(compgen -f -- "${cur}") )\n'
                    '            fi\n'
                    '            ;;'
                )
            elif cmd == "completion":
                cases.append(
                    '        completion)\n'
                    '            if [[ "${cur}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    '            elif [[ ${COMP_CWORD} -eq 2 ]]; then\n'
                    '                COMPREPLY=( $(compgen -W "bash zsh" -- "${cur}") )\n'
                    '            fi\n'
                    '            ;;'
                )
            else:
                cases.append(
                    f'        {cmd})\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                COMPREPLY=( $(compgen -W "{opts_str}" -- "${{cur}}") )\n'
                    f'            fi\n'
                    f'            ;;'
                )
        body = "\n".join(cases)
        return (
            "# bash completion for ssm (load via: eval \"$(ssm completion bash)\")\n"
            "_ssm_completion() {\n"
            "    local cur prev cmd\n"
            '    cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '    prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
            "\n"
            "    if [[ ${COMP_CWORD} -eq 1 ]]; then\n"
            f'        COMPREPLY=( $(compgen -W "{cmds_str}" -- "${{cur}}") )\n'
            "        return 0\n"
            "    fi\n"
            "\n"
            '    cmd="${COMP_WORDS[1]}"\n'
            '    case "${cmd}" in\n'
            f"{body}\n"
            "    esac\n"
            "}\n"
            "complete -o default -F _ssm_completion ssm\n"
        )

    if shell == "zsh":
        cases = []
        for cmd in commands:
            opts_str = " ".join(cmd_opts[cmd])
            if cmd == "describe":
                cases.append(
                    f'        describe)\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    f'            elif (( CURRENT == 3 )); then\n'
                    f'                _values "source" $sources\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd == "download":
                cases.append(
                    f'        download)\n'
                    f'            case "${{prev}}" in\n'
                    f'                --grid-family) _values "grid family" ns nsc; return ;;\n'
                    f'                -R|--resolution) _values "resolution" $resolutions; return ;;\n'
                    f'                --build-h5) _files; return ;;\n'
                    f'            esac\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    f'            elif (( CURRENT == 3 )); then\n'
                    f'                _values "source" $sources\n'
                    f'            elif (( CURRENT == 4 )); then\n'
                    f'                _files -/\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd in ("status", "export-aria2", "build"):
                cases.append(
                    f'        {cmd})\n'
                    f'            case "${{prev}}" in\n'
                    f'                -R|--resolution) _values "resolution" $resolutions; return ;;\n'
                    f'                -o|--output) _files; return ;;\n'
                    f'            esac\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    f'            elif (( CURRENT == 3 )); then\n'
                    f'                _alternative "sources:spectral source:({srcs_str})" "directories:directory:_files -/"\n'
                    f'            fi\n'
                    f'            ;;'
                )
            elif cmd == "register":
                cases.append(
                    '        register)\n'
                    '            if [[ "${cur}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    '            elif (( CURRENT == 3 )); then\n'
                    '                _files\n'
                    '            fi\n'
                    '            ;;'
                )
            elif cmd == "completion":
                cases.append(
                    '        completion)\n'
                    '            if [[ "${cur}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    '            elif (( CURRENT == 3 )); then\n'
                    '                _values "shell" bash zsh\n'
                    '            fi\n'
                    '            ;;'
                )
            else:
                cases.append(
                    f'        {cmd})\n'
                    f'            if [[ "${{cur}}" == -* ]]; then\n'
                    f'                _values "options" {opts_str}\n'
                    f'            fi\n'
                    f'            ;;'
                )
        body = "\n".join(cases)
        return (
            "#compdef ssm\n"
            '# zsh completion for ssm (load via: eval "$(ssm completion zsh)")\n'
            "_ssm() {\n"
            f"    local -a commands sources resolutions\n"
            f"    commands=({cmds_str})\n"
            f"    sources=({srcs_str})\n"
            f"    resolutions=({res_str})\n"
            "\n"
            "    if (( CURRENT == 2 )); then\n"
            '        _values "ssm command" $commands\n'
            "        return\n"
            "    fi\n"
            "\n"
            '    local cmd="${words[2]}"\n'
            '    local prev="${words[CURRENT-1]}"\n'
            '    local cur="${words[CURRENT]}"\n'
            "\n"
            '    case "${cmd}" in\n'
            f"{body}\n"
            "    esac\n"
            "}\n"
            'if [[ -n ${ZSH_VERSION-} ]]; then\n'
            "    compdef _ssm ssm 2>/dev/null || true\n"
            "fi\n"
        )

    raise ValueError(f"Unsupported shell {shell!r}; choose 'bash' or 'zsh'")


def cmd_completion(args) -> int:
    print(generate_completion(args.shell), end="")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ssm",
        description="stellarSpecModel spectral template downloader and grid builder",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sources", aliases=["archives"], help="list available spectral sources")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_sources)

    p = sub.add_parser("describe", help="show metadata and parameter ranges of a source")
    p.add_argument("source")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("download", help="pre-filter and download spectra with resume")
    p.add_argument("source", help="source name (phoenix, bosz2024, bosz2017, allende2018)")
    p.add_argument(
        "save_dir",
        nargs="?",
        default=None,
        help=f"output directory (default: {config.download_PATH}<source>/<resolution>)",
    )
    p.add_argument("--teff", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--logg", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--mh", "--feh", "--metallicity", dest="mh", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--alpha", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--cm", "--carbon", dest="cm", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--vmicro", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--resolution", "-R", type=_resolution, default=None)
    p.add_argument("--grid-family", default=None, choices=("ns", "nsc"),
                   help="Allende2018 grid family: 'ns' (fine 5D, default) or 'nsc' (coarse 3D)")
    p.add_argument("--wave-range", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--resample", type=_resample, default=None, help="e.g. log:1e-4, linear:1.0, R:50000")
    p.add_argument("--keep-raw", dest="keep_raw", action="store_true", default=True)
    p.add_argument("--no-keep-raw", dest="keep_raw", action="store_false")
    p.add_argument("--build-h5", default=None, metavar="PATH", help="merge into HDF5 after download")
    p.add_argument("--register", action="store_true", help="register built HDF5 in ModelRegistry")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--proxy", default=None, help="HTTP/HTTPS proxy URL")
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--refresh", action="store_true", help="refresh cached remote index listings")
    p.add_argument("--allow-full", action="store_true", help="allow downloading without parameter filters")
    p.add_argument("--dry-run", action="store_true", help="discover and populate queue without downloading")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("status", help="inspect SQLite queue status in save_dir (or source name)")
    p.add_argument("save_dir", help="download directory or source name (uses default download path)")
    p.add_argument("--resolution", "-R", type=_resolution, default=None,
                   help="resolution tier when specifying a source name")
    p.add_argument("--show-failed", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("export-aria2", help="export unfinished tasks to an aria2c -i file")
    p.add_argument("save_dir", help="download directory or source name (uses default download path)")
    p.add_argument("--resolution", "-R", type=_resolution, default=None,
                   help="resolution tier when specifying a source name")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--pending-only", action="store_true")
    p.add_argument("--proxy", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_export_aria2)

    p = sub.add_parser("build", help="merge a downloaded directory into a SpecGrid HDF5 file")
    p.add_argument("save_dir", help="download directory or source name (uses default download path)")
    p.add_argument("--resolution", "-R", type=_resolution, default=None,
                   help="resolution tier when specifying a source name")
    p.add_argument(
        "-o", "--output",
        default=None,
        help=f"output .h5 path (default: {config.grid_PATH}<model_id>.h5)",
    )
    p.add_argument("--wave-range", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--resample", type=_resample, default=None)
    p.add_argument(
        "--dtype",
        type=_dtype,
        default="float32",
        help="storage dtype for flux_tensor (e.g. float32, float64; default: float32)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes for raw file decoding (default: auto up to 8 for >=16 files)",
    )
    p.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="HDF5 flux_tensor compression algorithm (default: gzip)",
    )
    p.add_argument(
        "--compression-level",
        type=int,
        default=4,
        choices=range(0, 10),
        metavar="0-9",
        help="gzip compression level 0-9 (default: 4, ignored for lzf/none)",
    )
    p.add_argument("--model-id", default=None)
    p.add_argument("--register", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("list", help="list grids in the model registry")
    p.add_argument("--kind", default=None)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("register", help="register an existing HDF5 grid (file, directory, or --scan)")
    p.add_argument("path", nargs="?", default=None, help="HDF5 file or directory to register")
    p.add_argument("--scan", action="store_true", help="scan default grid_data/ and cache/ directories")
    p.add_argument("--model-id", default=None, help="custom model ID (single file only)")
    p.add_argument("--copy", action="store_true", help=f"copy .h5 into {config.grid_PATH}")
    p.add_argument("--overwrite", action="store_true", help="overwrite an existing model ID or file")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("remove", help="remove a model record from the registry (optionally delete its grid file)")
    p.add_argument("model_id")
    p.add_argument(
        "--delete-file",
        "--delete-grid-file",
        dest="delete_file",
        action="store_true",
        help="also delete the physical .h5 grid file on disk",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_remove)

    p = sub.add_parser("info", help="show metadata, axes and parameter values of a registered grid")
    p.add_argument("model_id")
    p.add_argument("--full-axes", action="store_true", help="print every grid value for all axes")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("completion", help="print bash/zsh tab-completion script for ssm")
    p.add_argument("shell", choices=("bash", "zsh"), help="target shell (bash or zsh)")
    p.set_defaults(func=cmd_completion)

    return parser


_RANGE_OPTS = {
    "--teff", "--logg", "--mh", "--feh", "--metallicity",
    "--alpha", "--cm", "--carbon", "--vmicro", "--wave-range",
}


def _normalize_argv(argv: list[str]) -> list[str]:
    """Allow ``--mh -2.0:0.5`` (argparse otherwise treats leading ``-`` as an option)."""
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _RANGE_OPTS and i + 1 < len(argv):
            val = argv[i + 1]
            if val.startswith("-"):
                out.append(f"{tok}={val}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def main(argv=None) -> int:
    parser = build_parser()
    argv = _normalize_argv(sys.argv[1:] if argv is None else list(argv))
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (ArchiveError, SelectionError, FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
