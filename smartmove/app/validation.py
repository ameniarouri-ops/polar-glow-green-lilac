"""CSV checks for the 561-feature SmartMove pipeline.

Predictions are refused unless names, order, and finite numeric values all pass.
An optional leading index column is reported and removed only when the remaining
columns already match the expected feature list exactly.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

INDEX_NAMES = {
    "",
    "#",
    "id",
    "index",
    "level_0",
    "observation",
    "observation_id",
    "row",
    "row_id",
    "unnamed: 0",
    "unnamed:0",
}


@dataclass
class ValidationResult:
    ok: bool
    frame: pd.DataFrame | None
    source_rows: int
    detected_columns: int
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    duplicate_columns: list[str] = field(default_factory=list)
    names_match: bool = False
    order_match: bool = False
    numeric_ok: bool = False
    bad_rows: list[dict[str, str]] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    index_column: str | None = None
    order_detail: str = ""


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _header(text: str) -> tuple[list[str], str]:
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = next(reader)
    except StopIteration as error:
        raise ValueError("The file is empty.") from error
    header = [name.strip() for name in header]
    if header and header[0].startswith("\ufeff"):
        header[0] = header[0].lstrip("\ufeff")
    return header, delimiter


def _is_index_name(name: str) -> bool:
    lowered = name.strip().lower()
    return lowered in INDEX_NAMES or lowered.startswith("unnamed")


def _truncate(items: list[str], limit: int = 8) -> str:
    if not items:
        return "None"
    shown = ", ".join(items[:limit])
    extra = len(items) - limit
    if extra > 0:
        return f"{shown} (+{extra} more)"
    return shown


def validate_frame(frame: pd.DataFrame, feature_names: list[str]) -> ValidationResult:
    """Validate a dataframe that already uses the caller-supplied column names."""
    return _validate_columns(frame.copy(), list(frame.columns), feature_names, index_column=None)


def validate_csv_bytes(raw: bytes, feature_names: list[str]) -> ValidationResult:
    if not raw or not raw.strip():
        raise ValueError("The uploaded file is empty.")

    text = _decode(raw)
    header, delimiter = _header(text)
    if not any(header):
        raise ValueError("The CSV header row is empty.")

    duplicates = sorted({name for name in header if name and header.count(name) > 1})
    try:
        frame = pd.read_csv(io.StringIO(text), sep=delimiter)
    except (pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"Could not parse this CSV: {error}") from error

    frame.columns = [str(column).strip() for column in frame.columns]
    if duplicates:
        result = ValidationResult(
            ok=False,
            frame=None,
            source_rows=int(len(frame)),
            detected_columns=len(header),
            duplicate_columns=duplicates,
            messages=[
                "Duplicate column names were found and rejected. "
                "Each of the 561 features must appear once."
            ],
        )
        return result

    index_column = None
    working = frame
    names = list(frame.columns)
    if (
        len(names) == len(feature_names) + 1
        and _is_index_name(names[0])
        and names[1:] == feature_names
    ):
        index_column = names[0]
        working = frame.drop(columns=[names[0]])
        names = list(working.columns)

    result = _validate_columns(working, names, feature_names, index_column)
    if len(header) < 10:
        result.messages.append(
            "Very few columns were detected. The file should be a comma-separated "
            "CSV with a header of the 561 feature names, not a raw whitespace matrix."
        )
    return result


def _validate_columns(
    frame: pd.DataFrame,
    names: list[str],
    feature_names: list[str],
    index_column: str | None,
) -> ValidationResult:
    expected = list(feature_names)
    messages: list[str] = []
    if index_column is not None:
        messages.append(
            f"Ignored leading index column {index_column!r}. "
            "It is not one of the 561 model inputs."
        )

    missing = [name for name in expected if name not in names]
    unexpected = [name for name in names if name not in expected]
    names_match = not missing and not unexpected and len(names) == len(expected)
    order_match = names == expected
    order_detail = ""
    if names_match and not order_match:
        mismatch = next(i for i, (got, want) in enumerate(zip(names, expected)) if got != want)
        order_detail = (
            f"Position {mismatch + 1} is {names[mismatch]!r}; "
            f"expected {expected[mismatch]!r}."
        )
        messages.append("Feature names match, but the column order does not. " + order_detail)
    elif missing or unexpected:
        if missing:
            messages.append("Missing columns: " + _truncate(missing))
        if unexpected:
            messages.append("Unexpected columns: " + _truncate(unexpected))
        if len(names) != len(expected):
            messages.append(
                f"Expected {len(expected)} feature columns after removing an index, "
                f"found {len(names)}."
            )

    bad_rows: list[dict[str, str]] = []
    numeric_ok = False
    aligned: pd.DataFrame | None = None

    if order_match:
        converted = frame[expected].apply(pd.to_numeric, errors="coerce")
        original = frame[expected]
        non_numeric_mask = original.notna() & converted.isna()
        values = converted.to_numpy(dtype=float)
        non_finite = ~np.isfinite(values)
        numeric_ok = not non_numeric_mask.to_numpy().any() and not non_finite.any()
        if not numeric_ok:
            row_count = len(converted)
            for position in range(row_count):
                reasons = []
                bad_columns = [
                    expected[col]
                    for col in range(len(expected))
                    if non_numeric_mask.iloc[position, col] or non_finite[position, col]
                ]
                if bad_columns:
                    if non_numeric_mask.iloc[position].any():
                        reasons.append("non-numeric")
                    if np.isnan(values[position]).any():
                        reasons.append("missing")
                    if np.isinf(values[position]).any():
                        reasons.append("infinite")
                    bad_rows.append(
                        {
                            "row": str(position + 1),
                            "issue": ", ".join(dict.fromkeys(reasons)),
                            "columns": _truncate(bad_columns, 4),
                        }
                    )
            messages.append(
                f"{len(bad_rows)} row(s) contain missing, infinite, or non-numeric values. "
                "Prediction was not run, and invalid rows were not dropped."
            )
        aligned = converted
    else:
        messages.append("Prediction was not run because the file failed validation.")

    ok = bool(order_match and numeric_ok and aligned is not None and len(aligned) > 0)
    if aligned is not None and len(aligned) == 0:
        ok = False
        messages.append("The CSV has a header but no observation rows.")

    if ok and index_column is None:
        messages.append("All validation checks passed.")
    elif ok:
        messages.append("Validation passed after the index column was set aside.")

    return ValidationResult(
        ok=ok,
        frame=aligned if order_match else None,
        source_rows=int(len(frame)),
        detected_columns=len(names) if index_column is None else len(names) + 1,
        missing=missing,
        unexpected=unexpected,
        names_match=names_match or order_match,
        order_match=order_match,
        numeric_ok=numeric_ok,
        bad_rows=bad_rows,
        messages=messages,
        index_column=index_column,
        order_detail=order_detail,
    )
