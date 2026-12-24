"""
cfizz tracks module.

Provides simple track drawing (BigWig / GTF / BED), ported from
the upstream reference implementation for visual style alignment.
"""

from cfizz.api.integrated.tracks.simple import (
    TrackConfig,
    SimpleTrack,
    format_y_axis_value,
    create_track,
    GenomeRange,
)

__all__ = [
    "TrackConfig",
    "SimpleTrack",
    "format_y_axis_value",
    "create_track",
    "GenomeRange",
]