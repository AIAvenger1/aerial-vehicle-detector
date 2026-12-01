"""Which frames of a training clip are used for training, which for validation."""
VAL_FRACTION = 0.2
GUARD = 2
UNREVIEWED_EVERY = 2


def frame_index(name: str) -> int:
    return int(name.rsplit("_f", 1)[1].split(".")[0])


def split_frames(labels: dict, meta: dict, include_unreviewed: bool = True) -> dict[str, str]:
    names = sorted(labels["frames"])
    pos = {n: i for i, n in enumerate(names)}
    reviewed = [n for n in names if labels["frames"][n]["reviewed"]]
    val = {n for n in names if frame_index(n) >= (1 - VAL_FRACTION) * meta["total_frames"]}
    if len(reviewed) >= 10 and not any(n in val for n in reviewed):
        val = set(reviewed[-max(1, round(VAL_FRACTION * len(reviewed))):])
    lo, hi = min(pos[n] for n in val), max(pos[n] for n in val)

    out, unreviewed_seen = {}, 0
    for n in names:
        role = "val" if n in val else ("skip" if lo - GUARD <= pos[n] <= hi + GUARD else "train")
        if not labels["frames"][n]["reviewed"]:
            unreviewed_seen += 1
            if not include_unreviewed or unreviewed_seen % UNREVIEWED_EVERY:
                role = "skip"
        out[n] = role
    return out
