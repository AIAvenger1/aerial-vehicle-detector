"""Distance of a vehicle from the camera, estimated from its box size.

Pinhole camera: an object of real length L at distance Z covers

    size_px = f_px * L / Z        ->        Z = f_px * L / size_px

where f_px is the focal length expressed in pixels:

    f_px = (frame_long_side / 2) / tan(HFOV / 2)

ASSUMPTIONS (none of these can be verified from the footage):
  1. HFOV = 73.7 deg. The clips carry no lens metadata. This is the horizontal
     field of view of a 24 mm-equivalent lens, the usual main camera on consumer
     drones (DJI Mavic / Air class). A real lens of 60 deg or 85 deg would scale
     every distance by about +30% / -18%.
  2. The field of view spans the LONG side of the frame, also for the portrait
     eval clip (assumed to be the same kind of camera turned 90 deg).
  3. Every vehicle is 4.5 m long (typical car). Trucks and buses are longer, so
     they are estimated closer than they really are.
  4. The LONG side of the box is the vehicle's length. Seen from above this holds
     for any heading: a 4.5 x 1.8 m car gives a long side of 4.45-4.85 m whatever
     its rotation. Seen obliquely from behind it does not hold, and the distance
     is then overestimated.
  5. Z is depth along the optical axis; off-axis and lens distortion are ignored.
"""
import math

HFOV_DEG = 73.7
CAR_LENGTH_M = 4.5
BANDS = {"0-200m": (0.0, 200.0), "200-400m": (200.0, 400.0)}


def focal_px(frame_w: int, frame_h: int, hfov_deg: float = HFOV_DEG) -> float:
    return (max(frame_w, frame_h) / 2) / math.tan(math.radians(hfov_deg) / 2)


def distance_m(box, frame_w: int, frame_h: int) -> float:
    """box = (x1, y1, x2, y2) in pixels of the original frame."""
    long_side = max(box[2] - box[0], box[3] - box[1])
    return focal_px(frame_w, frame_h) * CAR_LENGTH_M / max(long_side, 1e-6)


def band_of(dist: float) -> str | None:
    for name, (lo, hi) in BANDS.items():
        if lo <= dist < hi:
            return name
    return None


def px_for_distance(dist: float, frame_w: int, frame_h: int) -> float:
    """Inverse: how long (px) is a car at this distance."""
    return focal_px(frame_w, frame_h) * CAR_LENGTH_M / dist


if __name__ == "__main__":
    for w, h in [(1920, 1080), (3840, 2160), (2160, 3840)]:
        print(f"{w}x{h}: f = {focal_px(w, h):.0f} px | car at 200 m = {px_for_distance(200, w, h):.1f} px"
              f" | at 400 m = {px_for_distance(400, w, h):.1f} px")
