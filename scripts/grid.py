"""The MRMS square that holds a point. Every script must use this one, so that they agree on the square."""
import math

LAT0, LON0, D, NY, NX = 55.0, -130.0, 0.01, 3500, 7000   # outer north-west corner of the national MRMS grid


def cell(lat, lon, north=LAT0, west=LON0, ny=NY, nx=NX):
    """(row, column), or None outside the grid. Reports often sit exactly on a corner, where plain division can land
    just below the whole number and pick the wrong square. The small nudge prevents that."""
    r = math.floor((north - lat) / D + 1e-6); c = math.floor((lon - west) / D + 1e-6)
    return (r, c) if 0 <= r < ny and 0 <= c < nx else None
