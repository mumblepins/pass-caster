"""Pass metadata for every pass in the WSDOT Mountain Pass Conditions API.

IDs, names, coordinates and elevations are as WSDOT reports them
(MountainPassId, MountainPassName, Latitude, Longitude, ElevationInFeet),
checked against the API on 2026-12-19.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Pass:
    key: str
    wsdot_id: int      # MountainPassId: stable, preferred for matching
    name: str          # substring of WSDOT's MountainPassName (fallback matching)
    lat: float
    lon: float
    elevation_ft: int
    winter_closed: bool = False  # closed for the season, so no winter restriction history
    modeled: bool = False        # in the initial modeling set


PASSES: dict[str, Pass] = {p.key: p for p in [
    Pass("snoqualmie", 11, "Snoqualmie Pass", 47.410000, -121.405833, 3022, modeled=True),
    Pass("stevens", 10, "Stevens Pass", 47.745000, -121.093333, 4061, modeled=True),
    Pass("white", 12, "White Pass", 46.638333, -121.390000, 4500, modeled=True),
    Pass("blewett", 1, "Blewett Pass", 47.335298, -120.581068, 4102, modeled=True),
    Pass("manastash_ridge", 13, "Manastash Ridge", 46.881665, -120.424877, 2672),
    Pass("mt_baker_hwy", 6, "Mt. Baker Hwy", 48.864610, -121.668538, 4250),
    Pass("satus", 8, "Satus Pass", 45.984722, -120.653611, 3107),
    Pass("loup_loup", 14, "Loup Loup Pass", 48.387763, -119.889746, 4020),
    Pass("sherman", 9, "Sherman Pass", 48.606667, -118.480000, 5575),
    Pass("wauconda", 16, "Wauconda Pass", 48.726185, -118.959520, 4310),
    Pass("disautel", 15, "Disautel Pass", 48.281758, -119.143406, 3252),
    Pass("crystal_to_greenwater", 5, "Crystal to Greenwater", 47.073008, -121.577913, 2600),
    Pass("tiger_mountain", 17, "Tiger Mountain", 47.465743, -121.926995, 1377),
    Pass("chinook", 3, "Chinook Pass", 46.871700, -121.515483, 5430, winter_closed=True),
    Pass("cayuse", 2, "Cayuse Pass", 46.865575, -121.536110, 4675, winter_closed=True),
    Pass("north_cascade_hwy", 7, "North Cascade Hwy", 48.503490, -120.711912, 5477, winter_closed=True),
]}

PASSES_BY_ID: dict[int, Pass] = {p.wsdot_id: p for p in PASSES.values()}


def match_pass(wsdot_name: str) -> str | None:
    """Map a WSDOT MountainPassName to our pass key, or None if not in PASSES."""
    for p in PASSES.values():
        if p.name.lower() in wsdot_name.lower():
            return p.key
    return None


def pass_key(wsdot_name: str, wsdot_id: int | None = None) -> str:
    """Our key for any WSDOT pass: by ID, then by name, else a slug like
    'manastash_ridge' from 'Manastash Ridge I-82' for passes WSDOT adds later."""
    if wsdot_id is not None and wsdot_id in PASSES_BY_ID:
        return PASSES_BY_ID[wsdot_id].key
    known = match_pass(wsdot_name)
    if known:
        return known
    name = re.sub(r"\s+(I|US|SR)[\s-]*\d+.*$", "", wsdot_name.strip(), flags=re.I)
    name = re.sub(r"\s+pass$", "", name, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "unknown"
