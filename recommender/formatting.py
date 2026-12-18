"""Display helpers shared by the backend messages and the UI."""

from __future__ import annotations


def format_inr(amount: int | float) -> str:
    """Format rupees with Indian digit grouping: 1200 -> '₹1,200', 120000 -> '₹1,20,000'."""
    value = int(round(amount))
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{sign}₹{digits}"


def budget_range_label(band: str, low_max: int, medium_max: int) -> str:
    """Human-readable ₹ range for a budget band, e.g. 'medium (₹501–₹1,500)'."""
    if band == "low":
        return f"low (up to {format_inr(low_max)})"
    if band == "medium":
        return f"medium ({format_inr(low_max + 1)}–{format_inr(medium_max)})"
    if band == "high":
        return f"high (above {format_inr(medium_max)})"
    raise ValueError(f"Unknown budget band: {band}")
