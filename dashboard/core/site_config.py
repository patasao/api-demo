"""Per-site VAT, service charge and reporting segments.

VAT comes from vat_config.csv keyed on (country, is_long_stay), both read from all_hotel.
Service charge comes from svc_config.csv keyed on (site_id, eod_segment), sparse: no row
means no service charge.

Two reserved eod_segment values are not DOR lines but the multipliers used by every other
tab, and those two alone are gated by the show_svc tick box:

    Actual&Forecast Revenue -> SVCforRev
    Room Budget             -> SVCforBG

Per-line rates drive DOR Detail only and ignore the tick box, matching the workbook where
SVCMultiplier is referenced 53 times in DORDetail and nowhere else.
"""

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

REVENUE_LINE = "Actual&Forecast Revenue"
BUDGET_LINE = "Room Budget"
RESERVED_LINES = (REVENUE_LINE, BUDGET_LINE)

# Occupancy categories, not market segments. Excluded from segment-level tables; the rooms
# are still counted anywhere that is not broken down by segment.
NON_SEGMENTS = ("COMP", "HOUSEUSE", "HOUSE USE")


def _norm(v) -> str:
    return "" if v is None or pd.isna(v) else str(v).strip()


def _key(v) -> str:
    return _norm(v).upper().replace(" ", "")


def _truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return _key(v) in {"TRUE", "Y", "YES", "1"}


def _rate(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class SiteConfig:
    site_id: str
    country: str = ""
    is_long_stay: bool = False
    show_svc: bool = False
    show_vat: bool = True
    svc_rates: dict = field(default_factory=dict)
    _vat_accom: float = 0.0
    _vat_other: float = 0.0
    is_fallback: bool = False
    is_vat_missing: bool = False

    @classmethod
    def build(cls, site_id: str, all_hotel: pd.DataFrame, vat_config: pd.DataFrame,
              svc_config: pd.DataFrame, *, show_svc: bool = False,
              show_vat: bool = True) -> "SiteConfig":
        country, long_stay, found = _site_row(site_id, all_hotel)
        accom, other, missing = _vat_for(country, long_stay, vat_config)
        return cls(
            site_id=site_id,
            country=country,
            is_long_stay=long_stay,
            show_svc=show_svc,
            show_vat=show_vat,
            svc_rates=_svc_for(site_id, svc_config),
            _vat_accom=accom,
            _vat_other=other,
            is_fallback=not found,
            is_vat_missing=missing,
        )

    # -- service charge: the two reserved lines, gated by the tick box --

    def _reserved(self, line: str) -> float:
        return 1.0 + self.svc_rates.get(_key(line), 0.0) if self.show_svc else 1.0

    @property
    def svc_for_rev(self) -> float:
        return self._reserved(REVENUE_LINE)

    @property
    def svc_for_bg(self) -> float:
        return self._reserved(BUDGET_LINE)

    # -- service charge: per DOR line, never gated --

    def svc_rate_for(self, line: str) -> float:
        return self.svc_rates.get(_key(line), 0.0)

    def dor_line_multiplier(self, line: str) -> float:
        return 1.0 + self.svc_rate_for(line)

    # -- VAT, applied to revenue plus service charge --

    @property
    def vat_accom(self) -> float:
        return self._vat_accom if self.show_vat else 0.0

    @property
    def vat_other(self) -> float:
        return self._vat_other if self.show_vat else 0.0

    def taxable(self, amount: float, line: str) -> float:
        """Service charge is part of the VAT base."""
        return amount * self.dor_line_multiplier(line)

    def vat_amount(self, amount: float, line: str, kind: str = "accom") -> float:
        rate = self.vat_accom if kind == "accom" else self.vat_other
        return self.taxable(amount, line) * rate


def _site_row(site_id: str, all_hotel: pd.DataFrame) -> tuple[str, bool, bool]:
    if all_hotel is None or all_hotel.empty or "site_id" not in all_hotel:
        return "", False, False
    hit = all_hotel[all_hotel["site_id"] == site_id]
    if hit.empty:
        return "", False, False
    row = hit.iloc[0]
    return _norm(row.get("country")), _truthy(row.get("is_long_stay")), True


def _vat_for(country: str, long_stay: bool, vat_config: pd.DataFrame) -> tuple[float, float, bool]:
    """Exact (country, is_long_stay) match, falling back to the country's standard row."""
    if not country or vat_config is None or vat_config.empty:
        return 0.0, 0.0, True
    part = vat_config[vat_config["country"].map(_key) == _key(country)]
    if part.empty:
        return 0.0, 0.0, True

    flags = part["is_long_stay"].map(_truthy) if "is_long_stay" in part else None
    exact = part[flags == long_stay] if flags is not None else part
    row = exact.iloc[0] if not exact.empty else part[flags == False].iloc[0] \
        if flags is not None and not part[flags == False].empty else part.iloc[0]
    return _rate(row.get("vat_accom")), _rate(row.get("vat_other")), False


def _svc_for(site_id: str, svc_config: pd.DataFrame) -> dict:
    if svc_config is None or svc_config.empty or "site_id" not in svc_config:
        return {}
    part = svc_config[svc_config["site_id"] == site_id]
    return {_key(r["eod_segment"]): _rate(r["svc_rate"]) for _, r in part.iterrows()
            if _norm(r.get("eod_segment"))}


def _present(site_id: str, market_segment: pd.DataFrame) -> list[str]:
    if market_segment is None or market_segment.empty or "ms_dor" not in market_segment:
        return []
    part = market_segment[market_segment["site_id"] == site_id]
    seen = []
    for v in part["ms_dor"]:
        name = _norm(v)
        if name and name not in seen:
            seen.append(name)
    return seen


def _is_non_segment(name: str) -> bool:
    return _key(name) in {_key(n) for n in NON_SEGMENTS}


def segments(site_id: str, market_segment: pd.DataFrame) -> list[str]:
    """Reporting market segments: every ms_dor except the occupancy categories."""
    return sorted([s for s in _present(site_id, market_segment) if not _is_non_segment(s)])


def non_segment_labels(site_id: str, market_segment: pd.DataFrame) -> list[str]:
    """The occupancy categories that segment tables leave out."""
    return [s for s in _present(site_id, market_segment) if _is_non_segment(s)]
