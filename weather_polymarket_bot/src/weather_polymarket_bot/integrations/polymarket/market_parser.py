"""Rules parsing and bucket normalization for Polymarket weather markets."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from dateutil import parser as date_parser

from weather_polymarket_bot.domain.enums import TemperatureUnit
from weather_polymarket_bot.domain.models import MarketRules, RoundingSpec, TemperatureBucket

DEGREE_MARKERS = r"(?:\u00b0|\u00ba|Â°|Âº)?"

QUESTION_PATTERNS = [
    re.compile(
        r"(?i)(?:highest|max(?:imum)?)\s+temperature\s+in\s+(?P<city>.+?)\s+on\s+(?P<date>.+?)\??$"
    ),
]

STATION_PATTERNS = [
    re.compile(r"(?i)recorded at the (?P<station>.+?(?:airport station|station|airport|observatory))\b"),
    re.compile(r"(?i)from the (?P<station>.+?(?:airport station|station|airport|observatory))\b"),
    re.compile(r"(?i)settle(?:d|ment)?(?:s)? on the (?P<station>.+?(?:airport station|station|airport|observatory))\b"),
    re.compile(r"(?i)recorded by [^.]*? at the (?P<station>.+?(?:airport station|station|airport|observatory))\b"),
    re.compile(r"(?i)recorded by the (?P<station>.+? observatory)\b"),
]

SOURCE_URL_PATTERN = re.compile(r"https?://[^\s)]+")
BUCKET_UNIT_PATTERN = re.compile(rf"(?i){DEGREE_MARKERS}\s*(?P<unit>[CF])(?:\b|$)")
MEASURES_UNIT_PATTERN = re.compile(
    r"(?i)measures temperatures(?:\s+\w+){0,8}\s+(?P<unit>fahrenheit|celsius)"
)

EXACT_BUCKET_PATTERN = re.compile(
    rf"^\s*(?P<value>-?\d+(?:\.\d+)?)\s*{DEGREE_MARKERS}\s*(?P<unit>[CF])?\s*$",
    re.IGNORECASE,
)
RANGE_BUCKET_PATTERN = re.compile(
    rf"^\s*(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)\s*{DEGREE_MARKERS}\s*(?P<unit>[CF])?\s*$",
    re.IGNORECASE,
)
OPEN_HIGH_PATTERN = re.compile(
    rf"^\s*(?P<low>-?\d+(?:\.\d+)?)\s*{DEGREE_MARKERS}\s*(?P<unit>[CF])?\s*(?:\+|or higher|or above|and above)\s*$",
    re.IGNORECASE,
)
OPEN_LOW_PATTERN = re.compile(
    rf"^\s*(?P<high>-?\d+(?:\.\d+)?)\s*{DEGREE_MARKERS}\s*(?P<unit>[CF])?\s*(?:or below|or lower|and below)\s*$",
    re.IGNORECASE,
)

SLUG_BUCKET_PATTERNS = [
    re.compile(r"(?P<low>-?\d+)-(?P<high>-?\d+)(?P<unit>[cf])$", re.IGNORECASE),
    re.compile(r"(?P<value>-?\d+)(?P<unit>[cf])-or-higher$", re.IGNORECASE),
    re.compile(r"(?P<value>-?\d+)(?P<unit>[cf])-or-below$", re.IGNORECASE),
    re.compile(r"(?P<value>-?\d+)(?P<unit>[cf])orhigher$", re.IGNORECASE),
    re.compile(r"(?P<value>-?\d+)(?P<unit>[cf])orbelow$", re.IGNORECASE),
    re.compile(r"(?P<value>-?\d+)(?P<unit>[cf])$", re.IGNORECASE),
]


def normalize_whitespace(value: str) -> str:
    """Collapse whitespace and normalize unusual degree markers."""

    normalized = (
        value.replace("Âº", "\u00b0")
        .replace("Â°", "\u00b0")
        .replace("\u00ba", "\u00b0")
    )
    return re.sub(r"\s+", " ", normalized).strip()


def infer_unit(rules_text: str, bucket_labels: list[str]) -> TemperatureUnit:
    """Infer the market unit, preferring explicit bucket labels over mixed rules text."""

    bucket_counts = {TemperatureUnit.CELSIUS: 0, TemperatureUnit.FAHRENHEIT: 0}
    for label in bucket_labels:
        match = BUCKET_UNIT_PATTERN.search(normalize_whitespace(label))
        if not match:
            continue
        bucket_counts[TemperatureUnit(match.group("unit").upper())] += 1

    if bucket_counts[TemperatureUnit.CELSIUS] > bucket_counts[TemperatureUnit.FAHRENHEIT]:
        return TemperatureUnit.CELSIUS
    if bucket_counts[TemperatureUnit.FAHRENHEIT] > bucket_counts[TemperatureUnit.CELSIUS]:
        return TemperatureUnit.FAHRENHEIT

    measures_match = MEASURES_UNIT_PATTERN.search(rules_text)
    if measures_match:
        return (
            TemperatureUnit.CELSIUS
            if measures_match.group("unit").lower() == "celsius"
            else TemperatureUnit.FAHRENHEIT
        )

    lowered = rules_text.lower()
    if "celsius" in lowered and "fahrenheit" not in lowered:
        return TemperatureUnit.CELSIUS
    if "fahrenheit" in lowered and "celsius" not in lowered:
        return TemperatureUnit.FAHRENHEIT
    return TemperatureUnit.CELSIUS


def extract_city_and_date(question: str, fallback: datetime | None = None) -> tuple[str | None, date | None]:
    """Parse the city and date from the market question stem."""

    normalized = normalize_whitespace(question.rstrip("?"))
    for pattern in QUESTION_PATTERNS:
        match = pattern.search(normalized)
        if match:
            city = match.group("city").strip()
            parsed_date = date_parser.parse(
                match.group("date"),
                default=fallback or datetime.utcnow(),
                fuzzy=True,
            ).date()
            return city, parsed_date
    return None, fallback.date() if fallback else None


def extract_station_name(rules_text: str) -> str | None:
    """Extract the exact settlement station name when present."""

    normalized = normalize_whitespace(rules_text)
    for pattern in STATION_PATTERNS:
        match = pattern.search(normalized)
        if match:
            return match.group("station").strip()
    return None


def extract_source_url(rules_text: str) -> str | None:
    """Extract the settlement source URL."""

    match = SOURCE_URL_PATTERN.search(rules_text)
    return match.group(0).rstrip(".,);]") if match else None


def extract_rounding_spec(rules_text: str) -> RoundingSpec:
    """Parse rounding semantics from rules text."""

    lowered = rules_text.lower()
    if "whole degree" in lowered or "whole degrees" in lowered:
        return RoundingSpec(mode="whole_degree", step=1.0, notes="Whole-degree settlement buckets")
    if "nearest degree" in lowered:
        return RoundingSpec(mode="nearest_integer", step=1.0, notes="Nearest-integer rounding")
    return RoundingSpec()


def normalize_bucket_label(label: str, default_unit: TemperatureUnit) -> TemperatureBucket:
    """Normalize a bucket label into canonical bounds."""

    cleaned = normalize_whitespace(label.replace("degrees", "").replace("degree", ""))

    match = RANGE_BUCKET_PATTERN.match(cleaned)
    if match:
        unit = TemperatureUnit((match.group("unit") or default_unit.value).upper())
        return TemperatureBucket(
            outcome_name=cleaned,
            display_label=cleaned,
            lower_bound=float(match.group("low")),
            upper_bound=float(match.group("high")),
            unit=unit,
        )

    match = OPEN_HIGH_PATTERN.match(cleaned)
    if match:
        unit = TemperatureUnit((match.group("unit") or default_unit.value).upper())
        value = float(match.group("low"))
        return TemperatureBucket(
            outcome_name=cleaned,
            display_label=cleaned,
            lower_bound=value,
            upper_bound=None,
            unit=unit,
        )

    match = OPEN_LOW_PATTERN.match(cleaned)
    if match:
        unit = TemperatureUnit((match.group("unit") or default_unit.value).upper())
        value = float(match.group("high"))
        return TemperatureBucket(
            outcome_name=cleaned,
            display_label=cleaned,
            lower_bound=None,
            upper_bound=value,
            unit=unit,
        )

    match = EXACT_BUCKET_PATTERN.match(cleaned)
    if match:
        unit = TemperatureUnit((match.group("unit") or default_unit.value).upper())
        value = float(match.group("value"))
        return TemperatureBucket(
            outcome_name=cleaned,
            display_label=cleaned,
            lower_bound=value,
            upper_bound=value,
            unit=unit,
            is_exact_value=True,
        )

    raise ValueError(f"Unsupported bucket label: {label}")


def bucket_label_from_slug(slug: str) -> str | None:
    """Extract a bucket label from a Polymarket slug tail when titles omit it."""

    slug_tail = slug.split("/")[-1]
    compact_slug = slug_tail.replace("-", "").lower()
    for pattern in SLUG_BUCKET_PATTERNS:
        match = pattern.search(slug_tail)
        if not match:
            continue
        unit = match.groupdict().get("unit", "c").upper()
        if "low" in match.groupdict() and "high" in match.groupdict():
            return f"{match.group('low')}\u00b0{unit}-{match.group('high')}\u00b0{unit}".replace(
                f"\u00b0{unit}-",
                "-",
            )
        if "orhigher" in compact_slug:
            return f"{match.group('value')}\u00b0{unit}+"
        if "orbelow" in compact_slug:
            return f"{match.group('value')}\u00b0{unit} or below"
        return f"{match.group('value')}\u00b0{unit}"
    return None


def build_llm_fallback_payload(
    *,
    question: str,
    rules_text: str,
    bucket_labels: list[str],
) -> dict[str, Any]:
    """Create a structured fallback payload for an external parser/LLM."""

    return {
        "task": "extract_station_and_buckets",
        "question": question,
        "rules_text": rules_text,
        "bucket_labels": bucket_labels,
        "required_fields": [
            "city",
            "target_date",
            "settlement_station_name",
            "settlement_source_url",
            "unit",
            "rounding_semantics",
            "normalized_buckets",
        ],
    }


def parse_market_rules(
    *,
    question: str,
    rules_text: str,
    bucket_labels: list[str],
    fallback_datetime: datetime | None = None,
) -> MarketRules:
    """Parse market rules into station-aware structured metadata."""

    city, target_date = extract_city_and_date(question, fallback_datetime)
    unit = infer_unit(rules_text, bucket_labels)
    buckets = [normalize_bucket_label(label, unit) for label in bucket_labels]
    return MarketRules(
        city=city,
        target_date=target_date,
        station_name=extract_station_name(rules_text),
        settlement_source_url=extract_source_url(rules_text),
        unit=unit,
        buckets=buckets,
        rounding=extract_rounding_spec(rules_text),
        raw_rules_text=rules_text,
        llm_fallback_payload=build_llm_fallback_payload(
            question=question,
            rules_text=rules_text,
            bucket_labels=bucket_labels,
        ),
    )
