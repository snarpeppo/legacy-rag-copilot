"""Synthetic dataset generation and ingestion."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RECORD_LENGTH = 107
CENT = Decimal("0.01")


class RecordError(ValueError):
    """Raised when a fixed-width material record cannot be parsed."""

    def __init__(self, message: str, *, reason: str = "parse_error") -> None:
        super().__init__(message)
        self.reason = reason


class MaterialRecord(BaseModel):
    """Validated material master record decoded from the fixed-width layout."""

    model_config = ConfigDict(str_strip_whitespace=True)

    matnr: str = Field(pattern=r"^[0-9]{10}$")
    description: str
    family: str
    uom: str
    status: str
    stock: Decimal
    cost: Decimal
    updated: date
    location: str
    supplier: str

    @field_validator("stock", "cost")
    @classmethod
    def _quantize_money(cls, value: Decimal) -> Decimal:
        return value.quantize(CENT)


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _parse_amount(raw: str, field_name: str) -> Decimal:
    if len(raw) != 10 or raw[0] not in " +-" or not _is_ascii_digits(raw[1:]):
        raise RecordError(f"invalid {field_name} field: {raw!r}")
    digits = raw[1:]
    sign = "-" if raw[0] == "-" else ""
    value = Decimal(f"{sign}{digits[:7]}.{digits[7:]}").quantize(CENT)
    if value == 0:
        return Decimal("0.00")
    return value


def parse_fixed_record(line: str) -> MaterialRecord:
    """Parse one 107-character fixed-width record into a MaterialRecord."""
    if len(line) != RECORD_LENGTH:
        raise RecordError(
            f"expected {RECORD_LENGTH} characters, got {len(line)}"
        )

    matnr_raw = line[0:10]
    if not _is_ascii_digits(matnr_raw):
        raise RecordError(f"matnr must be 10 digits: {matnr_raw!r}")

    updated_raw = line[83:91]
    if not _is_ascii_digits(updated_raw):
        raise RecordError(
            f"updated must be numeric YYYYMMDD: {updated_raw!r}",
            reason="invalid_date",
        )
    try:
        updated = date(
            int(updated_raw[0:4]),
            int(updated_raw[4:6]),
            int(updated_raw[6:8]),
        )
    except ValueError as exc:
        raise RecordError(
            f"invalid updated date: {updated_raw!r}", reason="invalid_date"
        ) from exc

    return MaterialRecord(
        matnr=matnr_raw,
        description=line[10:50],
        family=line[50:56],
        uom=line[56:60],
        status=line[60:63],
        stock=_parse_amount(line[63:73], "stock"),
        cost=_parse_amount(line[73:83], "cost"),
        updated=updated,
        location=line[91:97],
        supplier=line[97:107],
    )
