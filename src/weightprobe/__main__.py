"""Entry point of `python -m weightprobe ...` and of the `weightprobe` script.

Importing `weightprobe.cli` loads every mode, numpy included, which takes most
of the lifetime of a short command. A Ctrl-C during that import used to end in
a Python traceback, because the error boundary (`weightprobe.cli.main`) was
not running yet. The import therefore happens here, inside its own handler,
and this module imports nothing heavy itself.

A Ctrl-C during the import does not always arrive as a `KeyboardInterrupt`.
numpy's compiled modules report a failed import of their core as
`ImportError: numpy._core.multiarray failed to import`, and Python 3.10 wraps
an exception raised while a class is created in a `RuntimeError` ("Error
calling __set_name__"). Both happen when the interrupt lands in that code. So
while the modes import, a SIGINT is also recorded, and an import that fails
after one arrived is reported as the interrupt it was.
"""
import signal
import sys

_sigint_during_import = False


def _record_sigint(signum, frame):
    """The default SIGINT handler, plus a note that it ran."""
    global _sigint_during_import
    _sigint_during_import = True
    raise KeyboardInterrupt


def _interrupted() -> int:
    """Ctrl-C before the mode is known: one line on stderr, exit code 130."""
    try:
        if sys.stderr is not None:
            sys.stderr.write("weightprobe: interrupted\n")
            sys.stderr.flush()
    except (OSError, ValueError):
        pass
    return 130


def _import_cli():
    """Import the modes with SIGINT recorded, if it has its default handler.

    A SIGINT that is ignored, or handled by a host program, is left alone, and
    so is a caller outside the main thread, where Python allows no handler.
    """
    global _sigint_during_import
    _sigint_during_import = False
    recording = False
    try:
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            signal.signal(signal.SIGINT, _record_sigint)
            recording = True
    except ValueError:
        pass
    try:
        from weightprobe.cli import main as cli_main
    finally:
        if recording:
            signal.signal(signal.SIGINT, signal.default_int_handler)
    return cli_main


def main(argv=None) -> int:
    try:
        cli_main = _import_cli()
    except KeyboardInterrupt:
        return _interrupted()
    except Exception:
        if _sigint_during_import:
            return _interrupted()
        raise
    try:
        return cli_main(argv)
    except KeyboardInterrupt:
        # Raised in the few statements of the boundary that run outside its
        # own try block.
        return _interrupted()


if __name__ == "__main__":
    sys.exit(main())
