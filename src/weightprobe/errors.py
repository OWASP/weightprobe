"""Errors and exit codes shared by every weightprobe mode.

weightprobe is a security tool, so "the check ran and found nothing" and "the
check could not run" must never look alike. A mode raises one of the classes
below when it cannot complete, and the CLI turns that into one line on stderr
and exit code 2. Exit code 1 stays reserved for a completed check that
flagged something.

    0    pass: the check completed and found nothing
    1    flagged or mismatch: the check completed and found something
    2    could not complete: usage error, unreadable or malformed input,
         a missing extra, or an internal error
    130  interrupted (Ctrl-C)
    141  the reader of stdout went away (closed pipe)
"""
from __future__ import annotations

EXIT_PASS = 0
EXIT_FLAGGED = 1
EXIT_ERROR = 2
EXIT_INTERRUPTED = 130
EXIT_PIPE = 141


class WeightprobeError(Exception):
    """Base class for "this check could not complete".

    The CLI prints the message as one stderr line and exits with EXIT_ERROR.
    """


class CouldNotRead(WeightprobeError):
    """An input is missing, unreadable, unlistable or malformed.

    The message names the path. Raise this instead of treating the input as
    empty: an input that was not read has not been checked.
    """


class MissingExtra(WeightprobeError):
    """A mode needs an optional extra that is not installed."""

    def __init__(self, mode: str, extra: str, module: str) -> None:
        # The three values are the exception args, so copy and pickle rebuild
        # the same error. The sentence is produced by __str__.
        super().__init__(mode, extra, module)
        self.mode = mode
        self.extra = extra
        self.module = module

    def __str__(self) -> str:
        return (
            f"{self.mode} needs the {self.extra} extra, which is not installed "
            f"(missing module: {self.module}). "
            f'Install it with: pip install "weightprobe[{self.extra}]"'
        )


__all__ = [
    "WeightprobeError",
    "CouldNotRead",
    "MissingExtra",
    "EXIT_PASS",
    "EXIT_FLAGGED",
    "EXIT_ERROR",
    "EXIT_INTERRUPTED",
    "EXIT_PIPE",
]
