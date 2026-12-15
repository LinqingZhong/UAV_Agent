"""Read-only PX4 endpoint check for an exported Agent takeoff/wait/land run.

Pass the JSON response from /api/agent/runs/<id>/events. The result applies
only to the two endpoints. It says nothing about the path or the full flight.
"""
import argparse
import json
import math
from pathlib import Path


PX4_HOVER_ENDPOINT_LIMIT_M = 0.06


def audit(report):
    run = report["run"]
    steps = [e for e in report["events"] if e["event"] == "instruction_step"]
    if (run["device"] != "OWL-01" or run["status"] != "completed"
            or [e["data"]["skill"] for e in steps] != ["takeoff", "wait", "land"]
            or [e["data"]["step"] for e in steps] != [1, 2, 3]
            or any(e["device"] != run["device"] or e["data"]["status"] != "completed"
                   or e["revision"] != steps[0]["revision"] for e in steps)):
        raise ValueError("incomplete or unrelated Agent steps")
    a, b = (e["data"]["state"] for e in steps[:2])
    for key in ("localization_session", "odom_frame", "odom_epoch"):
        if a[key] in (None, "") or a[key] != b[key]:
            raise ValueError("localization context changed or unavailable")
    for s in (a, b):
        if (s["armed"] is not True or s["airborne"] is not True or s["grounded"] is not False
                or s["localisation_ok"] is not True or s["mode"] != "OFFBOARD"
                or len(s["position"]) != 3
                or not all(type(x) in (int, float) and math.isfinite(x)
                           for x in (*s["position"], s["odom_stamp_s"]))):
            raise ValueError("invalid hover endpoint")
    dt = b["odom_stamp_s"] - a["odom_stamp_s"]
    if dt <= 0:
        raise ValueError("invalid odometry interval")
    dx, dy = (b["position"][i] - a["position"][i] for i in range(2))
    distance = math.hypot(dx, dy)
    return dict(run_id=run["id"], interval_s=dt, delta_xy_m=[dx, dy],
                px4_hover_endpoint_m=distance, limit_m=PX4_HOVER_ENDPOINT_LIMIT_M,
                endpoint_passed=distance <= PX4_HOVER_ENDPOINT_LIMIT_M + 1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    try:
        result = audit(json.loads(args.events.read_text(encoding="utf-8-sig")))
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(0 if result["endpoint_passed"] else 1)
