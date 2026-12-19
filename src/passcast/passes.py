"""Pass metadata. Coordinates are approximate summit locations; confirm against the
WSDOT API response (Latitude/Longitude fields) and update if needed."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Pass:
    key: str
    name: str          # substring that matches WSDOT's MountainPassName
    lat: float
    lon: float
    elevation_ft: int


PASSES: dict[str, Pass] = {
    "snoqualmie": Pass("snoqualmie", "Snoqualmie Pass", 47.4245, -121.4137, 3022),
    "stevens": Pass("stevens", "Stevens Pass", 47.7462, -121.0859, 4061),
    "white": Pass("white", "White Pass", 46.6382, -121.3753, 4500),
    "blewett": Pass("blewett", "Blewett Pass", 47.3354, -120.5788, 4102),
}


def match_pass(wsdot_name: str) -> str | None:
    """Map a WSDOT MountainPassName to our pass key, or None if not tracked."""
    for p in PASSES.values():
        if p.name.lower() in wsdot_name.lower():
            return p.key
    return None
