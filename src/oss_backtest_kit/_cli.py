"""Command line and loader options for the overfitting checkup."""

import argparse
import math
import os
import sys

from . import stats
from .loaders import LoaderError


FAIL_ON = ("never", "caution", "fail")
_CSV_OPTS = ("kind", "time_col", "value_col")
_FT_OPTS = ("strategy", "starting_balance")
_FLAG = {"kind": "--kind", "time_col": "--time-col", "value_col": "--value-col",
         "strategy": "--strategy", "starting_balance": "--starting-balance"}
_APPLIES = {"directory": _CSV_OPTS + ("starting_balance",), "a CSV file": _CSV_OPTS,
            "a freqtrade .json / .zip file": _FT_OPTS}


def _source_kind(path):
    if os.path.isdir(path):
        return "directory"
    return "a CSV file" if path.lower().endswith(".csv") else "a freqtrade .json / .zip file"


def _loader_args(source, opts):
    """Keep the loader options that fit this source; one that cannot apply is an error."""
    from .checkup import CheckupError

    given = {k: v for k, v in (opts or {}).items() if v is not None}
    unknown = sorted(set(given) - set(_FLAG))
    if unknown:
        raise CheckupError("unknown load option(s): %s" % ", ".join(unknown))
    if given and not isinstance(source, (str, os.PathLike)):
        raise CheckupError("load options only apply when the source is a file or directory path")
    if not given:
        return {}
    what = _source_kind(os.fspath(source))
    bad = [k for k in given if k not in _APPLIES[what]]
    if bad:
        raise CheckupError("%s does not apply to %s (it takes %s)" % (
            ", ".join(_FLAG[k] for k in bad), what if what != "directory" else "a directory",
            ", ".join(_FLAG[k] for k in _APPLIES[what])))
    return given


# ---- command line
def _seed(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a whole number" % text)
    if v < 0:
        raise argparse.ArgumentTypeError("must be 0 or more, got %d" % v)
    return v


def _balance(text):
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not a number" % text)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError("must be a positive number, got %s" % text)
    return v


def _parser(demo=False, validate=True):
    p = argparse.ArgumentParser(prog="python -m oss_backtest_kit.checkup",
                                description="Overfitting checkup for a backtest result.")
    p.add_argument("source", nargs="?" if demo else None,
                   help="result file (.csv, .json, .zip) or a directory of results")
    if demo:
        p.add_argument("--demo", action="store_true",
                       help="check built-in synthetic data (no source or --trials needed)")
    else:
        p.set_defaults(demo=False)
    p.add_argument("--trials", type=int if validate else None, default=None, metavar="N",
                   help="how many versions were tried in total, saved or not (default: number of results)")
    p.add_argument("--report", metavar="OUT.md", help="also write the Markdown report here")
    p.add_argument("--html", metavar="OUT.html", help="also write a single-file HTML report here")
    p.add_argument("--json", metavar="OUT.json",
                   help="also write the report as JSON here; '-' prints JSON instead of Markdown")
    p.add_argument("--fail-on", choices=FAIL_ON, default="never", dest="fail_on",
                   help="exit with status 1 when the overall verdict is this or worse: never (default), "
                        "caution or fail")
    p.add_argument("--select", metavar="NAME", help="with several results, describe this one (default: best Sharpe)")
    p.add_argument("--strategy", metavar="NAME", help="freqtrade file with several strategies: read this one")
    p.add_argument("--starting-balance", type=_balance if validate else None, metavar="X", dest="starting_balance",
                   help="freqtrade file without a starting balance: the amount the account started with")
    p.add_argument("--time-col", metavar="COL", dest="time_col", help="CSV: name of the date / time column")
    p.add_argument("--value-col", metavar="COL", dest="value_col",
                   help="CSV: name of the returns or equity column (needs --kind)")
    p.add_argument("--kind", choices=("returns", "equity") if validate else None, metavar="{returns,equity}",
                   help="CSV: whether the value column holds returns or equity")
    p.add_argument("--fill-flat", action="store_true", dest="fill_flat",
                   help="equity curve with missing days: repeat the last equity value on them "
                        "(only if the account truly did not change)")
    p.add_argument("--seed", type=_seed if validate else None, default=0,
                   help="bootstrap seed, a whole number >= 0 (default 0)")
    return p


def _parse_args(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    options = argv[:argv.index("--")] if "--" in argv else argv
    if "--demo" not in options:
        return _parser().parse_args(argv)

    # Collect demo conflicts before converting values or checking choices.
    parser = _parser(demo=True, validate=False)
    args = parser.parse_args(argv)
    conflicts = ["source file or directory"] if args.source is not None else []
    conflicts += ["--trials"] if args.trials is not None else []
    conflicts += [_FLAG[k] for k in _FLAG if getattr(args, k) is not None]
    conflicts += ["--select"] if args.select is not None else []
    conflicts += ["--fill-flat"] if args.fill_flat else []
    if conflicts:
        parser.error("--demo cannot be combined with: %s" % ", ".join(conflicts))
    return _parser(demo=True).parse_args(argv)


def _open_output(path, mode):
    return open(path, mode, encoding="utf-8", newline="\n")


def _write(path, text, mode="w"):
    with _open_output(path, mode) as fh:
        fh.write(text)


def _check_demo_outputs(report, html, json_path=None):
    from .checkup import CheckupError

    for path in (report, html, json_path):
        if path and os.path.lexists(path):
            raise CheckupError("File exists: %s" % path)
    if report and html and os.path.normcase(os.path.realpath(report)) == os.path.normcase(os.path.realpath(html)):
        raise CheckupError("--report and --html point to the same output file")
    _check_json_path(report, html, json_path)


def _check_json_path(report, html, json_path):
    from .checkup import CheckupError

    if not json_path:
        return
    same = lambda a, b: os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))  # noqa: E731
    for flag, other in (("--report", report), ("--html", html)):
        if other and same(other, json_path):
            raise CheckupError("%s and --json point to the same output file" % flag)


def exit_status(overall, fail_on="never"):
    """Exit status for a finished checkup: 1 when ``fail_on`` is caution / fail and the verdict reaches it."""
    if fail_on not in FAIL_ON:
        raise ValueError("fail_on must be one of %s, got %r" % (", ".join(FAIL_ON), fail_on))
    if fail_on == "caution" and overall in ("caution", "fail"):
        return 1
    return 1 if fail_on == "fail" and overall == "fail" else 0


def _write_demo_outputs(report, html, rep, md):
    if not (report and html):
        if report:
            _write(report, md, mode="x")
        if html:
            _write(html, rep.to_html(), mode="x")
        return

    page = rep.to_html()
    # Reserve both names before writing, including aliases only the filesystem can detect.
    with _open_output(report, "x") as markdown_file:
        try:
            html_file = _open_output(html, "x")
        except OSError:
            created = os.fstat(markdown_file.fileno())
            markdown_file.close()
            try:
                if os.path.samestat(created, os.lstat(report)):
                    os.unlink(report)
            except OSError:
                pass  # The original open error is the one to report.
            raise
        with html_file:
            markdown_file.write(md)
            html_file.write(page)


def _refuse_overwrite(source, outputs):
    """Fail before reading anything if an output path is an input file (same path or hard link)."""
    from .checkup import CheckupError

    inputs = [source]
    if os.path.isdir(source):
        inputs = [e.path for e in os.scandir(source) if e.is_file()]
    for out in outputs:
        if out and os.path.exists(out) and any(os.path.exists(i) and os.path.samefile(i, out) for i in inputs):
            raise CheckupError("the output would overwrite an input file (%s); choose another output path" % out)


def main(argv=None):
    """Command line entry. Exit status 0 when the checkup ran, 2 on input errors.

    With ``--fail-on caution`` or ``--fail-on fail``, a checkup that ran and whose overall
    verdict reaches that level exits with 1 instead of 0 (the reports are still written).
    """
    from .checkup import CheckupError, checkup

    args = _parse_args(argv)
    json_file = args.json if args.json != "-" else None
    try:
        if args.demo:
            _check_demo_outputs(args.report, args.html, json_file)
            from ._demo import demo_report
            rep = demo_report(seed=args.seed)
        else:
            _check_json_path(args.report, args.html, json_file)
            _refuse_overwrite(args.source, (args.report, args.html, json_file))
            opts = {k: getattr(args, k) for k in ("strategy", "starting_balance", "time_col", "value_col", "kind")}
            rep = checkup(args.source, n_trials=args.trials, select=args.select, seed=args.seed, load_options=opts,
                         fill_flat=args.fill_flat)
        md = rep.to_markdown()
        data = rep.to_json() if args.json else None
        if args.demo:
            _write_demo_outputs(args.report, args.html, rep, md)
            if json_file:
                _write(json_file, data, mode="x")
        else:
            if args.report:
                _write(args.report, md)
            if args.html:
                _write(args.html, rep.to_html())
            if json_file:
                _write(json_file, data)
    except (CheckupError, LoaderError, stats.StatsError, OSError, ValueError, OverflowError) as e:
        sys.stderr.write("error: %s\n" % e)
        return 2
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    sys.stdout.write(data if args.json == "-" else md)
    return exit_status(rep.overall, args.fail_on)


if __name__ == "__main__":
    sys.exit(main())
