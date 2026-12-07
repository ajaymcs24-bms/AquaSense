
"""
AquaSense Government Water Data Connector

Source:
National Water Data Portal (NWDP)
Central Ground Water Board (CGWB)

Downloads historical manual groundwater chemical records
from state-wise CSV resources published on NWDP.

IMPORTANT:
These are periodic monitoring observations, not live sensor data.
The source observation dates are preserved.
"""

from __future__ import annotations

import re
import logging
from io import BytesIO
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin

import pandas as pd
import requests


logger = logging.getLogger(__name__)

NWDP_DATASET_URL = (
    "https://nwdp.nwic.gov.in/dataset/"
    "ground-water-quality-manual-chemical-parameters-cgwb-f-gfg"
)

NWDP_DATASET_ID = (
    "ground-water-quality-manual-chemical-parameters-cgwb-f-gfg"
)

SOURCE_NAME = "Central Ground Water Board (CGWB)"

SOURCE_DESCRIPTION = (
    "Manual groundwater chemical-quality observations "
    "published through India's National Water Data Portal."
)

REQUEST_TIMEOUT = 60

HEADERS = {
    "User-Agent": "AquaSense-Water-Research/1.0"
}


# --------------------------------------------------
# OFFICIAL SOURCE REGISTRY
# --------------------------------------------------

OFFICIAL_SOURCES = [
    {
        "name": "World Health Organization",
        "type": "drinking_water_guidelines",
        "url": "https://www.who.int/health-topics/water-sanitation-and-health"
    },
    {
        "name": "Bureau of Indian Standards",
        "type": "indian_drinking_water_standards",
        "url": "https://www.bis.gov.in/"
    },
    {
        "name": "Central Ground Water Board",
        "type": "groundwater_monitoring",
        "url": "https://cgwb.gov.in/en/ground-water-quality"
    },
    {
        "name": "National Water Data Portal",
        "type": "government_dataset",
        "url": "https://nwdp.nwic.gov.in/"
    },
    {
        "name": "Jal Jeevan Mission WQMIS",
        "type": "drinking_water_testing",
        "url": "https://ejalshakti.gov.in/WQMIS/"
    },
    {
        "name": "Central Pollution Control Board",
        "type": "surface_water_monitoring",
        "url": "https://cpcb.nic.in/"
    },
    {
        "name": "India Open Government Data",
        "type": "government_data_catalogue",
        "url": "https://www.data.gov.in/"
    }
]


def get_source_registry():

    return {
        "retrieved_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "sources": OFFICIAL_SOURCES
    }


# --------------------------------------------------
# HTML LINK DISCOVERY
# --------------------------------------------------

class DatasetLinkParser(HTMLParser):
    """
    Reads resource title links and CSV download links
    from the official NWDP dataset page.
    """

    def __init__(self):

        super().__init__()

        self.links = []
        self.current_link = None

    def handle_starttag(self, tag, attrs):

        if tag.lower() != "a":
            return

        attributes = dict(attrs)

        href = attributes.get("href")

        if href:
            self.current_link = {
                "href": href,
                "text": ""
            }

    def handle_data(self, data):

        if self.current_link is not None:
            self.current_link["text"] += data

    def handle_endtag(self, tag):

        if tag.lower() == "a" and self.current_link:

            self.links.append(self.current_link)
            self.current_link = None


def discover_cgwb_resources(timeout=REQUEST_TIMEOUT):

    response = requests.get(
        NWDP_DATASET_URL,
        headers=HEADERS,
        timeout=timeout
    )

    response.raise_for_status()

    parser = DatasetLinkParser()
    parser.feed(response.text)

    resources = []
    pending_title = None

    for link in parser.links:

        title = link["text"].strip()
        href = urljoin(NWDP_DATASET_URL, link["href"])

        # Select historical manual chemical datasets.
        if (
            "Ground Water Quality Chemical Parameters CGWB"
            in title
            and "1961 - 2025" in title
        ):

            pending_title = title
            continue

        if pending_title and (
            ".csv" in href.lower()
            or "download" in href.lower()
        ):

            if ".csv" in href.lower():

                resources.append({
                    "title": pending_title,
                    "url": href,
                    "source": SOURCE_NAME,
                    "dataset_page": NWDP_DATASET_URL,
                    "coverage": "1961-2025"
                })

                pending_title = None

    # Deduplicate exact URLs.
    unique = {}
    for resource in resources:
        unique[resource["url"]] = resource

    return list(unique.values())


# --------------------------------------------------
# STATE FILTERING
# --------------------------------------------------

def normalize_location(value):

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).lower()
    ).strip()


def resource_matches_state(resource, requested_state):

    if not requested_state:
        return True

    title = normalize_location(resource["title"])
    state = normalize_location(requested_state)

    return state in title


# --------------------------------------------------
# DOWNLOAD OFFICIAL CSV
# --------------------------------------------------

def download_cgwb_resource(resource, timeout=REQUEST_TIMEOUT):

    response = requests.get(
        resource["url"],
        headers=HEADERS,
        timeout=timeout
    )

    response.raise_for_status()

    if not response.content:
        raise ValueError("Government CSV resource is empty.")

    frame = pd.read_csv(
        BytesIO(response.content),
        low_memory=False
    )

    if frame.empty:
        raise ValueError(
            "The selected government dataset contains no records."
        )

    frame.columns = [
        str(column).strip()
        for column in frame.columns
    ]

    return frame


# --------------------------------------------------
# NORMALIZE CGWB FIELD NAMES
# --------------------------------------------------

def find_column(frame, possible_names):

    normalized = {
        re.sub(
            r"[^a-z0-9]+",
            "",
            str(column).lower()
        ): column
        for column in frame.columns
    }

    for candidate in possible_names:

        key = re.sub(
            r"[^a-z0-9]+",
            "",
            candidate.lower()
        )

        if key in normalized:
            return normalized[key]

    return None


def normalize_cgwb_records(frame):

    output = frame.copy()

    aliases = {
        "state": [
            "State",
            "State Name"
        ],

        "district": [
            "District",
            "District Name"
        ],

        "block": [
            "Block",
            "Block Name"
        ],

        "tehsil": [
            "Tehsil",
            "Taluk"
        ],

        "village": [
            "Village",
            "Village Name"
        ],

        "station": [
            "Station",
            "Station Name"
        ],

        "sample_date": [
            "Data Acquisition Time",
            "Date",
            "Sample Date"
        ],

        "latitude": [
            "Latitude",
            "Lat"
        ],

        "longitude": [
            "Longitude",
            "Long",
            "Lon"
        ]
    }

    for standard_name, possible_names in aliases.items():

        actual = find_column(
            output,
            possible_names
        )

        if actual:
            output[standard_name] = output[actual]

    date_column = "sample_date"

    if date_column in output.columns:

        output[date_column] = pd.to_datetime(
            output[date_column],
            errors="coerce"
        )

    return output


# --------------------------------------------------
# FETCH STATE OR ALL-INDIA DATA
# --------------------------------------------------

def fetch_cgwb_groundwater(
    state=None,
    max_states=None,
    timeout=REQUEST_TIMEOUT
):
    """
    Fetch historical CGWB chemical-quality CSV data.

    state=None:
        Fetch all discoverable historical state resources.

    state="Karnataka":
        Fetch only the matching state resource.

    max_states:
        Optional safety limit for testing.

    Returns a dictionary containing:
        data
        source_metadata
        errors
    """

    retrieved_at = datetime.now(
        timezone.utc
    ).isoformat()

    resources = discover_cgwb_resources(
        timeout=timeout
    )

    if not resources:

        raise RuntimeError(
            "No historical CGWB CSV download resources "
            "were discovered on the NWDP dataset page."
        )

    if state:

        resources = [
            resource
            for resource in resources
            if resource_matches_state(resource, state)
        ]

        if not resources:

            raise ValueError(
                f"No CGWB historical resource was found "
                f"for state: {state}"
            )

    if max_states is not None:

        resources = resources[:max_states]

    frames = []
    errors = []
    successful_sources = []

    for resource in resources:

        try:

            frame = download_cgwb_resource(
                resource,
                timeout=timeout
            )

            frame = normalize_cgwb_records(frame)

            frame["source_name"] = SOURCE_NAME
            frame["source_url"] = resource["url"]
            frame["source_title"] = resource["title"]

            frames.append(frame)

            successful_sources.append({
                "title": resource["title"],
                "url": resource["url"],
                "records": int(len(frame))
            })

            logger.info(
                "Downloaded %s records from %s",
                len(frame),
                resource["title"]
            )

        except Exception as error:

            logger.exception(
                "CGWB resource download failed: %s",
                resource["title"]
            )

            errors.append({
                "resource": resource["title"],
                "url": resource["url"],
                "error": str(error)
            })

    if not frames:

        raise RuntimeError(
            "No CGWB datasets could be downloaded. "
            "Check network access and official portal availability."
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False
    )

    return {
        "data": combined,
        "source_metadata": {
            "source": SOURCE_NAME,
            "dataset_page": NWDP_DATASET_URL,
            "coverage_label": "1961-2025",
            "retrieved_at": retrieved_at,
            "resource_count": len(successful_sources),
            "record_count": int(len(combined)),
            "resources": successful_sources,
            "data_type": "periodic_manual_groundwater_observations",
            "is_realtime": False
        },
        "errors": errors
    }


# --------------------------------------------------
# PARAMETER NAME MATCHING
# --------------------------------------------------

PARAMETER_ALIASES = {
    "ph": [
        "ph",
        "potential of hydrogen"
    ],

    "tds": [
        "tds",
        "total dissolved solids",
        "solids"
    ],

    "conductivity": [
        "conductivity",
        "electric conductivity",
        "ec"
    ],

    "hardness": [
        "hardness",
        "total hardness"
    ],

    "sulfate": [
        "sulfate",
        "sulphate"
    ],

    "nitrate": [
        "nitrate",
        "nitrate n"
    ],

    "fluoride": [
        "fluoride"
    ],

    "arsenic": [
        "arsenic"
    ],

    "iron": [
        "iron"
    ],

    "lead": [
        "lead"
    ],

    "uranium": [
        "uranium"
    ],

    "chloride": [
        "chloride"
    ],

    "calcium": [
        "calcium"
    ],

    "magnesium": [
        "magnesium"
    ],

    "manganese": [
        "manganese"
    ],

    "chromium": [
        "chromium"
    ],

    "cadmium": [
        "cadmium"
    ],

    "copper": [
        "copper"
    ],

    "zinc": [
        "zinc"
    ],

    "nickel": [
        "nickel"
    ],

    "phosphate": [
        "phosphate"
    ],

    "alkalinity": [
        "alkalinity",
        "total alkalinity"
    ]
}


def normalize_parameter_name(value):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).lower()
    )


def identify_cgwb_parameter(uploaded_column, cgwb_frame):

    uploaded_name = normalize_parameter_name(
        uploaded_column
    )

    possible_names = []

    for canonical, aliases in PARAMETER_ALIASES.items():

        normalized_aliases = [
            normalize_parameter_name(alias)
            for alias in aliases
        ]

        if (
            uploaded_name == canonical
            or uploaded_name in normalized_aliases
        ):

            possible_names.extend(aliases)
            possible_names.append(canonical)

    if not possible_names:
        return None

    for column in cgwb_frame.columns:

        normalized_column = normalize_parameter_name(
            column
        )

        for candidate in possible_names:

            normalized_candidate = normalize_parameter_name(
                candidate
            )

            if normalized_column == normalized_candidate:
                return column

            # Allow descriptive official names such as
            # "Potential of Hydrogen (pH)".
            if (
                normalized_candidate in normalized_column
                and len(normalized_candidate) >= 4
            ):
                return column

    return None


# --------------------------------------------------
# STATE / DISTRICT COMPARISON
# --------------------------------------------------

def compare_parameter_by_location(
    government_frame,
    parameter_column,
    location_level="state"
):
    """
    Summarize actual CGWB measurements by state or district.

    Does not apply WHO/BIS thresholds.
    Does not claim the observations represent all drinking water.
    """

    if location_level not in ("state", "district", "block", "village"):
        raise ValueError(
            "Location level must be state, district, block or village."
        )

    if location_level not in government_frame.columns:
        raise ValueError(
            f"Government data does not contain {location_level}."
        )

    if parameter_column not in government_frame.columns:
        raise ValueError(
            "Requested parameter is not available in CGWB records."
        )

    working = government_frame.copy()

    working["_numeric_value"] = pd.to_numeric(
        working[parameter_column],
        errors="coerce"
    )

    working = working.dropna(
        subset=[location_level, "_numeric_value"]
    )

    grouped = (
        working.groupby(location_level)["_numeric_value"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )

    grouped = grouped.sort_values(
        "mean",
        ascending=False
    )

    records = []

    for _, row in grouped.iterrows():

        records.append({
            "location": str(row[location_level]),
            "sample_count": int(row["count"]),
            "mean": round(float(row["mean"]), 5),
            "median": round(float(row["median"]), 5),
            "minimum": round(float(row["min"]), 5),
            "maximum": round(float(row["max"]), 5)
        })

    return records


# --------------------------------------------------
# UPLOADED DATA VS CGWB DATA
# --------------------------------------------------

def compare_uploaded_parameter(
    uploaded_statistics,
    uploaded_parameter,
    government_frame,
    location_level="state",
    location_value=None
):
    """
    Compare uploaded CSV mean with compatible CGWB observations.

    IMPORTANT:
    This function only gives a descriptive comparison.
    Before interpreting the numeric difference, verify:
    - measurement units
    - sample type
    - parameter definition
    - sampling period
    """

    official_column = identify_cgwb_parameter(
        uploaded_parameter,
        government_frame
    )

    if not official_column:

        return {
            "status": "not_found",
            "uploaded_parameter": uploaded_parameter,
            "message": (
                "No matching CGWB parameter was identified."
            )
        }

    uploaded_mean = uploaded_statistics.get("mean")

    if uploaded_mean is None:

        return {
            "status": "missing_uploaded_mean",
            "uploaded_parameter": uploaded_parameter,
            "official_parameter": official_column
        }

    working = government_frame.copy()

    if location_value and location_level in working.columns:

        working = working[
            working[location_level].astype(str).str.casefold()
            == str(location_value).casefold()
        ]

    values = pd.to_numeric(
        working[official_column],
        errors="coerce"
    ).dropna()

    if values.empty:

        return {
            "status": "no_matching_observations",
            "uploaded_parameter": uploaded_parameter,
            "official_parameter": official_column,
            "location": location_value
        }

    official_mean = float(values.mean())

    date_column = "sample_date"

    latest_observation = None

    if date_column in working.columns:

        dates = pd.to_datetime(
            working[date_column],
            errors="coerce"
        ).dropna()

        if not dates.empty:
            latest_observation = dates.max().isoformat()

    return {
        "status": "descriptive_comparison_pending_unit_verification",
        "uploaded_parameter": uploaded_parameter,
        "official_parameter": official_column,
        "location_level": location_level,
        "location": location_value,
        "uploaded_mean": float(uploaded_mean),
        "cgwb_mean": round(official_mean, 5),
        "cgwb_minimum": round(float(values.min()), 5),
        "cgwb_maximum": round(float(values.max()), 5),
        "cgwb_sample_count": int(values.count()),
        "latest_observation_date": latest_observation,
        "numeric_difference": round(
            float(uploaded_mean) - official_mean,
            5
        ),
        "unit_verified": False,
        "source": SOURCE_NAME,
        "source_url": NWDP_DATASET_URL,
        "warning": (
            "This is a descriptive comparison only. "
            "Verify measurement units, water source, "
            "parameter definition and sample dates before "
            "drawing a scientific conclusion."
        )
    }
