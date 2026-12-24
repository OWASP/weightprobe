"""Entry point of `python -m weightprobe ...` and of the `weightprobe` script.

Importing `weightprobe.cli` loads every mode, numpy included, which takes most
of the lifetime of a short command. A Ctrl-C during that import used to end in
a Python traceback, because the error boundary (`weightprobe.cli.main`) was
not running yet. The import therefore happens here, inside its own handler,
and this module imports nothing heavy itself.
"""
import sys


def _interrupted() -> int:
    """Ctrl-C before the mode is known: one line on stderr, exit code 130."""
    try:
        if sys.stderr is not None:
            sys.stderr.write("weightprobe: interrupted\n")
            sys.stderr.flush()
    except (OSError, ValueError):
        pass
    return 130


def main(argv=None) -> int:
    try:
        from weightprobe.cli import main as cli_main
        return cli_main(argv)
    except KeyboardInterrupt:
        # Raised while the modes were still being imported, or in the few
        # statements of the boundary that run outside its own try block.
        return _interrupted()


if __name__ == "__main__":
    sys.exit(main())
