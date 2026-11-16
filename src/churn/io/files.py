"""Reading and writing text streams: CSV data files and JSON reports.

Low-level errors from the file system and parsers are translated into ``DataLoadError``
with the original exception chained, so the cause is preserved for debugging.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from churn.exceptions import DataLoadError


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Raises:
        DataLoadError: the file does not exist, is not a file, cannot be read or parsed,
            or contains no data.
    """
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Data file not found: {path}")
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError(f"Data file is empty: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"Data file is not a valid CSV file: {path}") from exc
    except OSError as exc:
        raise DataLoadError(f"Data file cannot be read: {path} ({exc})") from exc
    if frame.empty:
        raise DataLoadError(f"Data file contains a header but no rows: {path}")
    return frame


def write_csv(
    frame: pd.DataFrame, path: Path, *, index: bool = False, encoding: str = "utf-8"
) -> Path:
    """Write a DataFrame to CSV, creating parent directories as needed.

    Use ``encoding="utf-8-sig"`` for files meant to be opened in Excel: the byte order
    mark makes Excel read Polish characters correctly.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, encoding=encoding)
    return path


def write_json(data: dict[str, Any], path: Path) -> Path:
    """Write a dictionary to a UTF-8 JSON file, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    return path


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dictionary.

    Raises:
        DataLoadError: the file does not exist or is not valid JSON.
    """
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError as exc:
        raise DataLoadError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataLoadError(f"File is not valid JSON: {path}") from exc
