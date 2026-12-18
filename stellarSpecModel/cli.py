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


def _resolve_save_dir(value: str) -> Path:
    """Accept either a filesystem directory or a source name (using default download_PATH)."""
    p = Path(value).expanduser()
    if p.exists() or "/" in value or "\\" in value or value.startswith("."):
        return p.resolve()
    try:
        src = get_source(value)
    except UnknownArchiveError:
        return p.resolve()
    return default_save_dir(src.meta.name)


def cmd_status(args) -> int:
    save_dir = _resolve_save_dir(args.save_dir)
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
        _resolve_save_dir(args.save_dir),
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
        _resolve_save_dir(args.save_dir),
        args.output,
        register=args.register,
        model_id=args.model_id,
        overwrite=args.overwrite,
        wave_range=args.wave_range,
        resample=args.resample,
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


def cmd_info(args) -> int:
    from .specmodel import SpecModel
    model = SpecModel.get(args.model_id, lazy=True)
    meta = model.metadata
    if args.json:
        print(json.dumps(meta, indent=2, default=str))
    else:
        for key in sorted(meta):
            print(f"{key:<22}: {meta[key]}")
        print(f"{'shape':<22}: {tuple(model.grid.shape)}")
        print(f"{'n_wave':<22}: {model.grid.n_wave}")
    model.grid.close()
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
        help=f"output directory (default: {config.download_PATH}<source>)",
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
    p.add_argument("--show-failed", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("export-aria2", help="export unfinished tasks to an aria2c -i file")
    p.add_argument("save_dir", help="download directory or source name (uses default download path)")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--pending-only", action="store_true")
    p.add_argument("--proxy", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_export_aria2)

    p = sub.add_parser("build", help="merge a downloaded directory into a SpecGrid HDF5 file")
    p.add_argument("save_dir", help="download directory or source name (uses default download path)")
    p.add_argument("-o", "--output", required=True, help="output .h5 path")
    p.add_argument("--wave-range", type=_range, default=None, metavar="MIN:MAX")
    p.add_argument("--resample", type=_resample, default=None)
    p.add_argument("--model-id", default=None)
    p.add_argument("--register", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("list", help="list grids in the model registry")
    p.add_argument("--kind", default=None)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="show metadata of a registered grid")
    p.add_argument("model_id")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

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
