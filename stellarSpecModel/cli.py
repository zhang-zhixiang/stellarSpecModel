"""Command line interface: ``python -m stellarSpecModel.cli`` or ``ssm``."""

from __future__ import annotations

import argparse
import json
import sys

from . import config
from .archive.api import DownloadCancelled, from_archive, describe_archive, list_archives
from .excepts import ArchiveError, ConfirmationRequired, SelectionError


# ---------------------------------------------------------------------------
# argument helpers
# ---------------------------------------------------------------------------
def _range(text: str) -> tuple[float, float]:
    for sep in (':', '..'):
        if sep in text:
            low, high = text.split(sep, 1)
            return float(low), float(high)
    value = float(text)
    return value, value


def _resample(text: str | None):
    if not text:
        return None
    if ':' not in text:
        raise argparse.ArgumentTypeError(
            "resample must look like 'log:1e-4' or 'linear:1.0'"
        )
    method, step = text.split(':', 1)
    return {'method': method, 'step': float(step)}


def _selection_kwargs(args) -> dict:
    kwargs = {}
    if args.teff:
        kwargs['teff'] = args.teff
    if args.logg:
        kwargs['logg'] = args.logg
    if args.feh:
        kwargs['metallicity'] = args.feh
    if args.alpha is not None:
        kwargs['alpha'] = args.alpha
    if args.carbon is not None:
        kwargs['carbon'] = args.carbon
    if args.nitrogen is not None:
        kwargs['nitrogen'] = args.nitrogen
    if args.vmicro is not None:
        kwargs['microturbulence'] = args.vmicro
    if args.resolution:
        kwargs['resolution'] = args.resolution
    if args.wave_range:
        kwargs['wave_range'] = args.wave_range
    if args.resample:
        kwargs['resample'] = args.resample
    return kwargs


def _has_ranges(kwargs) -> bool:
    return any(key in kwargs for key in ('teff', 'logg', 'metallicity'))


def _common_download_args(parser):
    parser.add_argument('--cache-dir', default=None,
                        help=f"download cache (default: {config.archive_PATH})")
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--refresh', action='store_true',
                        help='ignore cached listings/manifests and re-discover')
    parser.add_argument('--snapshot', default=None,
                        help='pinned snapshot label (default: today, UTC)')
    parser.add_argument('--json', action='store_true', help='machine-readable output')


def _selection_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--teff', type=_range, default=None, metavar='MIN:MAX')
    parser.add_argument('--logg', type=_range, default=None, metavar='MIN:MAX')
    parser.add_argument('--feh', '--metallicity', dest='feh', type=_range,
                        default=None, metavar='MIN:MAX')
    parser.add_argument('--alpha', type=float, default=None)
    parser.add_argument('--carbon', type=float, default=None)
    parser.add_argument('--nitrogen', type=float, default=None)
    parser.add_argument('--vmicro', '--microturbulence', dest='vmicro',
                        type=float, default=None)
    parser.add_argument('--resolution', default=None)
    parser.add_argument('--wave-range', type=_range, default=None, metavar='MIN:MAX')
    parser.add_argument('--resample', type=_resample, default=None,
                        help="e.g. log:1e-4 or linear:1.0 (default: archive native)")
    return parser


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_archives(args):
    if args.json:
        print(json.dumps([_spec_summary(s) for s in list_archives()], indent=2))
        return 0
    print(f"{'archive':<12} {'release':<12} {'resolution':<22} description")
    print('-' * 100)
    for spec in list_archives():
        print(f"{spec.name:<12} {spec.release:<12} {spec.default_resolution:<22} "
              f"{spec.display_name}")
    return 0


def _spec_summary(spec) -> dict:
    return {
        'name': spec.name,
        'display_name': spec.display_name,
        'release': spec.release,
        'homepage': spec.homepage,
        'doi': spec.doi,
        'license': spec.license,
        'citations': list(spec.citations),
        'axes': sorted(spec.axes),
        'fixed_axes': dict(spec.fixed_axes),
        'resolutions': list(spec.resolutions),
        'default_resolution': spec.default_resolution,
    }


def cmd_describe(args):
    info = describe_archive(args.archive)
    spec = info['spec']
    space = info['parameter_space']
    if args.json:
        payload = _spec_summary(spec)
        payload['parameter_space'] = space
        payload['help'] = info['help']
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print(f"{spec.display_name}  [{spec.name}]")
    print('=' * 78)
    print(f"homepage     : {spec.homepage}")
    print(f"release      : {spec.release}")
    print(f"doi          : {spec.doi or '-'}")
    print(f"license      : {spec.license}")
    print(f"citations    : {'; '.join(spec.citations)}")
    print(f"wavelength   : {spec.coverage[0]:g} - {spec.coverage[1]:g} A"
          if spec.coverage else "wavelength   : -")
    print(f"resolutions  : {', '.join(spec.resolutions)} "
          f"(default {spec.default_resolution})")
    print()
    print('Selectable parameter ranges')
    print('-' * 78)
    for name, entry in space.items():
        if name == 'resolution':
            continue
        print(f"  {name:<8} {_format_space_entry(entry)}")
    if info['help']:
        print()
        print(info['help'])
    return 0


def _format_space_entry(entry) -> str:
    if 'values' in entry:
        values = entry['values']
        text = 'values: ' + ', '.join(f"{v:g}" for v in values)
    elif 'step' in entry:
        text = f"min={entry['min']:g}, max={entry['max']:g}, step={entry['step']:g}"
    else:
        text = f"min={entry.get('min')}, max={entry.get('max')}"
    if entry.get('note'):
        text += f"  ({entry['note']})"
    return text


def cmd_plan(args):
    plan = from_archive(args.archive, **_selection_kwargs(args), download=False,
                        plan_only=True, cache_dir=args.cache_dir,
                        offline=args.offline, refresh=args.refresh,
                        workers=args.workers)
    if args.json:
        print(json.dumps({
            'archive': plan.archive,
            'release': plan.release,
            'selection': plan.selection.as_dict(),
            'n_files': plan.n_files,
            'cached_files': plan.cached_files,
            'estimated_bytes': plan.estimated_bytes,
        }, indent=2))
    else:
        print(plan.summary())
        print()
        print('Nothing was downloaded.  Run "ssm fetch" or "ssm build".')
    return 0


def _confirm(plan) -> bool:
    print()
    print(plan.summary())
    print()
    try:
        answer = input('Download and build this grid? [y/N] ').strip().lower()
    except EOFError:
        return False
    return answer in ('y', 'yes')


def _interactive_selection(space: dict) -> dict:
    print('Available parameter ranges:')
    for name, entry in space.items():
        if name == 'resolution':
            continue
        print(f"  {name:<8} {_format_space_entry(entry)}")
    print()
    kwargs = {}
    prompts = [
        ('teff', 'Teff range (K), e.g. 3500:8000', _range),
        ('logg', 'log g range, e.g. 0:5', _range),
        ('feh', 'metallicity [M/H] range, e.g. -1:0.5', _range),
    ]
    for key, prompt, parser in prompts:
        try:
            text = input(f"{prompt} [blank=skip]: ").strip()
        except EOFError:
            text = ''
        if text:
            kwargs['metallicity' if key == 'feh' else key] = parser(text)
    if not any(k in kwargs for k in ('teff', 'logg', 'metallicity')):
        print('No ranges given; refusing to download a whole archive.')
        raise SelectionError('no selection provided')
    return kwargs


def cmd_fetch(args):
    kwargs = _selection_kwargs(args)
    if not _has_ranges(kwargs):
        if args.json:
            raise SelectionError('provide --teff/--logg/--feh')
        kwargs.update(_interactive_selection(describe_archive(args.archive)['parameter_space']))
    plan = from_archive(args.archive, **kwargs, download=False, plan_only=True,
                        cache_dir=args.cache_dir, offline=args.offline,
                        refresh=args.refresh, workers=args.workers)
    if not args.yes and plan.estimated_bytes > 0 and not _confirm(plan):
        raise DownloadCancelled('cancelled')
    paths = from_archive(args.archive, **kwargs, download=True, fetch_only=True,
                         cache_dir=args.cache_dir, offline=args.offline,
                         refresh=args.refresh, workers=args.workers,
                         confirm=lambda p: True, allow_large=True, progress=True)
    if args.json:
        print(json.dumps({'n_files': len(paths)}))
    else:
        print(f"Downloaded {len(paths)} file(s) into the archive cache.")
    return 0


def cmd_build(args):
    kwargs = _selection_kwargs(args)
    if not _has_ranges(kwargs):
        if args.json:
            raise SelectionError('provide --teff/--logg/--feh or run interactively')
        kwargs.update(_interactive_selection(describe_archive(args.archive)['parameter_space']))
    common = dict(cache_dir=args.cache_dir, offline=args.offline,
                  refresh=args.refresh, workers=args.workers,
                  snapshot=args.snapshot, grid_dir=args.grid_dir,
                  overwrite=args.overwrite, allow_partial=not args.strict,
                  progress=not args.json)
    if not args.yes:
        plan = from_archive(args.archive, **kwargs, download=False,
                            plan_only=True, cache_dir=args.cache_dir,
                            offline=args.offline, refresh=args.refresh,
                            workers=args.workers)
        if plan.estimated_bytes > 0 and not _confirm(plan):
            raise DownloadCancelled('cancelled')
        common['allow_large'] = True
        common['confirm'] = lambda p: True
    else:
        common['allow_large'] = True
        common['confirm'] = lambda p: True

    grid = from_archive(args.archive, **kwargs, **common)
    if args.json:
        from pathlib import Path
        grid_dir = Path(args.grid_dir or config.grid_PATH).expanduser()
        print(json.dumps({'id': grid.metadata.get('id'),
                          'shape': list(grid.shape),
                          'n_wave': grid.n_wave,
                          'n_valid': int(grid.valid_mask.sum()),
                          'path': str(grid_dir / f"{grid.metadata.get('id')}.h5")},
                         default=str))
    else:
        print(f"Grid id  : {grid.metadata.get('id')}")
        print(f"shape    : {tuple(grid.shape)}  ({grid.n_wave} wavelength points)")
        print(f"valid    : {int(grid.valid_mask.sum())}/{grid.valid_mask.size}")
        print(f"citation : {'; '.join(grid.metadata.get('citations', []))}")
    return 0


def cmd_list(args):
    from .specmodel import SpecModel
    SpecModel.list_models(kind=args.kind)
    return 0


def cmd_info(args):
    from .specmodel import SpecModel
    model = SpecModel.get(args.model_id, lazy=True)
    meta = model.metadata
    if args.json:
        print(json.dumps(meta, indent=2, default=str))
    else:
        for key in sorted(meta):
            print(f"{key:<20}: {meta[key]}")
        print(f"{'shape':<20}: {tuple(model.grid.shape)}")
        print(f"{'n_wave':<20}: {model.grid.n_wave}")
    model.grid.close()
    return 0


def cmd_citations(args):
    spec = describe_archive(args.archive)['spec']
    print(f"{spec.display_name} ({spec.name})")
    print(f"License: {spec.license}")
    print('Please cite:')
    for citation in spec.citations:
        print(f"  - {citation}")
    if spec.doi:
        print(f"  - data DOI: {spec.doi}")
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='ssm',
        description='stellarSpecModel archive downloader and grid builder',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('archives', help='list available archives')
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_archives)

    p = sub.add_parser('describe', help='show parameter ranges of an archive')
    p.add_argument('archive')
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_describe)

    selection = _selection_parser()

    p = sub.add_parser('plan', parents=[selection], help='show what would be downloaded')
    p.add_argument('archive')
    _common_download_args(p)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser('fetch', parents=[selection], help='download files only')
    p.add_argument('archive')
    p.add_argument('--grid-dir', default=None)
    p.add_argument('--yes', '-y', action='store_true')
    _common_download_args(p)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser('build', parents=[selection], help='download and build a grid')
    p.add_argument('archive')
    p.add_argument('--grid-dir', default=None)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--strict', action='store_true',
                   help='fail if the selection contains archive holes')
    p.add_argument('--yes', '-y', action='store_true')
    _common_download_args(p)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser('list', help='list grids in the model registry')
    p.add_argument('--kind', default=None)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser('info', help='show metadata of a registered grid')
    p.add_argument('model_id')
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_info)

    p = sub.add_parser('citations', help='show required citations for an archive')
    p.add_argument('archive')
    p.set_defaults(func=cmd_citations)

    return parser


_RANGE_OPTS = {'--teff', '--logg', '--feh', '--metallicity', '--wave-range'}


def _normalize_argv(argv):
    """Allow ``--feh -0.5:0.0`` (argparse otherwise treats it as an option)."""
    out = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in _RANGE_OPTS and index + 1 < len(argv):
            value = argv[index + 1]
            if value.startswith('-') and (':' in value or '..' in value):
                out.append(f"{token}={value}")
                index += 2
                continue
        out.append(token)
        index += 1
    return out


def main(argv=None) -> int:
    parser = build_parser()
    argv = _normalize_argv(sys.argv[1:] if argv is None else list(argv))
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except DownloadCancelled as exc:
        print(f"cancelled: {exc}", file=sys.stderr)
        return 1
    except ConfirmationRequired as exc:
        print(str(exc), file=sys.stderr)
        if exc.plan is not None:
            print(exc.plan.summary(), file=sys.stderr)
        return 1
    except (ArchiveError, SelectionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
