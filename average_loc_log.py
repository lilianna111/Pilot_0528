#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import ast
import json
from pathlib import Path
from collections import defaultdict


EXCLUDE_PREFIXES = (
    "Pitch, Roll, Yaw",
    "Longitude, Latitude, Altitude",
)


def parse_value(value_str):
    value_str = value_str.strip()
    try:
        return ast.literal_eval(value_str)
    except Exception:
        try:
            return float(value_str)
        except Exception:
            return value_str


def parse_line(line):
    """
    Parse one localization log line.
    Only parse key=value fields.
    Final pose/result fields such as:
        Pitch, Roll, Yaw: [...]
        Longitude, Latitude, Altitude: [...]
    are ignored and will not be saved.
    """
    row = {}

    parts = line.strip().split(" | ")
    if not parts:
        return None

    first = parts[0].strip()
    prefix = "Localization Thread calculated frames:"
    if first.startswith(prefix):
        try:
            row["frame"] = int(first.replace(prefix, "").strip())
        except Exception:
            pass

    for part in parts[1:]:
        part = part.strip()
        if not part:
            continue

        if any(part.startswith(p) for p in EXCLUDE_PREFIXES):
            continue

        if "=" not in part:
            continue

        key, value = part.split("=", 1)
        key = key.strip()
        value = parse_value(value)

        row[key] = value

    return row


def flatten_numeric(obj, prefix=""):
    """
    Recursively flatten numeric values.

    Examples:
        crop_ms -> crop_ms
        opt_levels_ms[0] -> opt_levels_ms[0]
        opt_breakdown[level=2].res -> opt_breakdown[level=2].res
        opt_breakdown[level=2].res_detail.depth -> ...
    """
    items = {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "frame":
                continue

            new_prefix = f"{prefix}.{key}" if prefix else str(key)

            if key == "opt_breakdown" and isinstance(value, list):
                for entry in value:
                    if not isinstance(entry, dict):
                        continue

                    level = entry.get("level", None)
                    if level is None:
                        level_prefix = f"{new_prefix}[]"
                    else:
                        level_prefix = f"{new_prefix}[level={level}]"

                    for sub_key, sub_value in entry.items():
                        if sub_key == "level":
                            continue

                        sub_prefix = f"{level_prefix}.{sub_key}"
                        items.update(flatten_numeric(sub_value, sub_prefix))
            else:
                items.update(flatten_numeric(value, new_prefix))

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            new_prefix = f"{prefix}[{i}]"
            items.update(flatten_numeric(value, new_prefix))

    elif isinstance(obj, (int, float)):
        items[prefix] = float(obj)

    return items


def average_log(input_path, loc_threshold=100.0):
    input_path = Path(input_path)

    rows = []
    removed_frames = []

    with input_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = parse_line(line)
            if not row:
                continue

            loc_ms = row.get("loc_ms", None)
            if loc_ms is None:
                continue

            if float(loc_ms) > loc_threshold:
                removed_frames.append(row.get("frame", None))
                continue

            rows.append(row)

    sums = defaultdict(float)
    counts = defaultdict(int)

    for row in rows:
        flat = flatten_numeric(row)
        for key, value in flat.items():
            sums[key] += value
            counts[key] += 1

    averages = {
        key: sums[key] / counts[key]
        for key in sorted(sums.keys())
    }

    result = {
        "total_valid_rows": len(rows),
        "removed_rows": len(removed_frames),
        "removed_frames": removed_frames,
        "loc_ms_threshold": loc_threshold,
        "averages": averages,
    }

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input localization log txt file.")
    parser.add_argument("--out", default=None, help="Output json file. If omitted, only print.")
    parser.add_argument("--loc_threshold", type=float, default=100.0)
    args = parser.parse_args()

    result = average_log(args.input, args.loc_threshold)

    print(f"Valid rows: {result['total_valid_rows']}")
    print(f"Removed rows: {result['removed_rows']}")
    print(f"Removed frames: {result['removed_frames']}")
    print()

    for key, value in result["averages"].items():
        print(f"{key}: {value:.6f}")

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()