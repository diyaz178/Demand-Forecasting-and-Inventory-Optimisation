"""Plain-language error messages for users (CR-03).

Known problems are shown as one clear message and a hint, with no Python
traceback. The full technical details still go to the log file.
"""
import sys

from .data_loading import SchemaError

HINTS = {
    SchemaError: "Check that the file is the original Rossmann CSV and that no columns were renamed or deleted.",
    FileNotFoundError: "Put train.csv, test.csv and store.csv in the data\\raw folder, then run again.",
    AssertionError: "A data-quality check failed. See the [FAIL] lines in the log for which one.",
    ValueError: "A value in the input data or settings is not valid. See the log for details.",
}


class UserError(Exception):
    """An error caused by user input (for example an unknown store number)."""


def friendly_exit(exc, log_path=None):
    hint = next((h for t, h in HINTS.items() if isinstance(exc, t)), None)
    if isinstance(exc, UserError):
        hint = None
    lines = [f"ERROR: {exc}"]
    if hint:
        lines.append(f"What to do: {hint}")
    if log_path:
        lines.append(f"Full details: {log_path}")
    print("\n".join(lines), file=sys.stderr)
    return 1
