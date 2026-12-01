"""MAS4TE: six self-contained demonstration tests for distance-based market matching."""

import argparse
import json
import math
from datetime import datetime, timedelta

from dateutil import rrule as rr
from assume.common.market_objects import MarketConfig, MarketProduct
from battery_market_clearing import BatteryClearing

START = datetime(2023, 5, 8, 13)
END = START + timedelta(weeks=1)

# Illustrative coordinates
AACHEN = (50.7753, 6.0839)
LIEGE = (50.6330, 5.5670)

# Optimisation solvers may return residuals around 1e-8 rather than exact zero.
# Ignore negligible individual trades; compare expected volumes with tolerance.
MIN_TRADE_KW = 1e-6
VOLUME_TOLERANCE_KW = 1e-5


def make_order(unit_id, volume, price, coordinates):
    """Create an ASSUME order: +volume=seller, -volume=buyer; price in EUR/kWh."""
    lat, lon = coordinates
    return {
        "bid_id": f"{unit_id}_0",
        "unit_id": unit_id,
        "start_time": START,
        "end_time": END,
        "volume": volume,
        "price": price,
        "node": "n1",  # Everyone belongs to the same market, regardless of distance.
        "c_rate": 1,
        "blockchain_address": f"0x{unit_id}",
        "lat": lat,
        "lon": lon,
        "only_hours": [],
        "agent_addr": None,
    }


def make_config(match_by_distance=True):
    """Return the same standalone market configuration used by the earlier tests."""
    params = {"allowed_c_rates": [1]}
    if match_by_distance:
        params["match_by_distance"] = True

    return MarketConfig(
        market_id="BatteryMarket",
        opening_hours=rr.rrule(rr.WEEKLY, dtstart=START, until=END, cache=True),
        opening_duration=timedelta(hours=1),
        market_mechanism="battery_clearing",
        product_type="power",
        market_products=[
            MarketProduct(timedelta(hours=24 * 7), 1, timedelta(hours=12))
        ],
        additional_fields=["c_rate", "blockchain_address", "lat", "lon"],
        param_dict=params,
        minimum_bid_price=0,
        volume_unit="kW",
    )


def get_results(orders, match_by_distance=True):
    """Clear a fresh orderbook and collect seller->buyer matches and total kW."""
    accepted, _rejected, _meta, _flows = BatteryClearing(
        make_config(match_by_distance)
    ).clear(orders, [(START, END, None)])

    matches = {}
    total_kw = 0.0
    for order in accepted:
        if order["volume"] <= 0:
            continue  # Seller side only: don't count each matched trade twice.
        total_kw += order["accepted_volume"]
        for match in json.loads(order["matches"]):
            kw = float(match["volume"])
            if kw <= MIN_TRADE_KW:
                continue  # Discard tiny floating-point residuals.
            buyer = match["bid_id"].removesuffix("_0")
            key = (order["unit_id"], buyer)
            matches[key] = matches.get(key, 0.0) + kw
    return matches, total_kw


def print_matches(matches, total_kw):
    if not matches:
        print("    No trades")
    else:
        for (seller, buyer), kw in sorted(matches.items()):
            print(f"    {seller} -> {buyer}: {kw:.3f} kW")
    print(f"    Total traded: {total_kw:.3f} kW")


def run_case(number, title, explanation, orders, expected_matches, expected_kw):
    print(f"\n{'=' * 68}")
    print(f"CASE {number}: {title}")
    print(f"Purpose: {explanation}")
    print("-" * 68)

    try:
        actual, total_kw = get_results(orders)
        print_matches(actual, total_kw)

        if not math.isclose(total_kw, expected_kw, rel_tol=0, abs_tol=VOLUME_TOLERANCE_KW):
            raise AssertionError(
                f"Expected total {expected_kw:.3f} kW, got {total_kw:.6f} kW"
            )
        if set(actual) != set(expected_matches):
            raise AssertionError(
                f"Expected pairs {sorted(expected_matches)}, got {sorted(actual)}"
            )
        for pair, expected_pair_kw in expected_matches.items():
            if not math.isclose(
                actual[pair], expected_pair_kw,
                rel_tol=0, abs_tol=VOLUME_TOLERANCE_KW,
            ):
                raise AssertionError(
                    f"{pair}: expected {expected_pair_kw:.3f} kW, "
                    f"got {actual[pair]:.6f} kW"
                )

        print("Result: PASS")
        return True
    except Exception as exc:
        print(f"Result: FAIL ({type(exc).__name__}: {exc})")
        print("Expected matches:")
        print_matches(expected_matches, expected_kw)
        return False


def cases():
    """Yield the SAME six cases previously spread across two test scripts."""
    return [
        (
            1,
            "Closer seller beats a cheaper distant seller",
            "Distance influences matching when both sellers' prices are eligible.",
            [
                make_order("S_01", +1, 0.10, AACHEN),
                make_order("S_02", +1, 0.05, LIEGE),
                make_order("B_01", -1, 0.30, AACHEN),
            ],
            {("S_01", "B_01"): 1.0},
            1.0,
        ),
        (
            2,
            "Limited seller capacity is shared between two buyers",
            "Use all 3 kW; supply the nearer 2 kW buyer before the farther one.",
            [
                make_order("S_01", +3, 0.10, AACHEN),
                make_order("B_01", -2, 0.30, AACHEN),
                make_order("B_02", -2, 0.30, LIEGE),
            ],
            {("S_01", "B_01"): 2.0, ("S_01", "B_02"): 1.0},
            3.0,
        ),
        (
            3,
            "Price restrictions override distance",
            "Reject the nearby seller whose ask is higher than the buyer's bid.",
            [
                make_order("S_01", +1, 0.40, AACHEN),
                make_order("S_02", +1, 0.10, LIEGE),
                make_order("B_01", -1, 0.30, AACHEN),
            ],
            {("S_02", "B_01"): 1.0},
            1.0,
        ),
        (
            4,
            "No compatible bids means no trades",
            "The clearing must safely handle zero price-eligible pairs.",
            [
                make_order("S_01", +1, 0.40, AACHEN),
                make_order("B_01", -1, 0.30, AACHEN),
            ],
            {},
            0.0,
        ),
        (
            5,
            "Global optimum is better than greedy nearest-first matching",
            "Two crossed matches give a lower total distance than taking the "
            "single closest pair first.",
            [
                make_order("S_01", +1, 0.10, (50.0, 6.0)),
                make_order("S_02", +1, 0.10, (50.0, 8.0)),
                make_order("B_01", -1, 0.30, (50.0, 6.1)),
                make_order("B_02", -1, 0.30, (50.0, 5.0)),
            ],
            {("S_01", "B_02"): 1.0, ("S_02", "B_01"): 1.0},
            2.0,
        ),
        (
            6,
            "Maximum traded volume takes priority over shortest distance",
            "The two-stage LP trades 2 kW across longer distances instead of "
            "only 1 kW locally.",
            [
                make_order("S_01", +1, 0.10, (50.0, 6.0)),
                make_order("S_02", +1, 0.20, (50.0, 3.0)),
                make_order("B_01", -1, 0.30, (50.0, 6.0)),
                make_order("B_02", -1, 0.15, (50.0, 9.0)),
            ],
            {("S_01", "B_02"): 1.0, ("S_02", "B_01"): 1.0},
            2.0,
        ),
    ]


def compare_old_and_new():
    """Optional legacy demonstration from test_distance_matching.py."""
    print(f"\n{'=' * 68}")
    print("BONUS: Original price-based pairing vs distance-based pairing")
    print("Same buyers and sellers in Aachen and Liege; only the mode changes.")
    print("-" * 68)

    coordinates = {
        "B_01": (50.7753, 6.0839),  # Aachen
        "B_02": (50.6330, 5.5670),  # Liege
        "S_01": (50.7700, 6.0900),  # Aachen
        "S_02": (50.6400, 5.5700),  # Liege
    }

    def build_orders():
        return [
            make_order("S_01", +1, 0.10, coordinates["S_01"]),
            make_order("S_02", +1, 0.05, coordinates["S_02"]),
            make_order("B_01", -1, 0.30, coordinates["B_01"]),
            make_order("B_02", -1, 0.20, coordinates["B_02"]),
        ]

    for mode, name in ((False, "OLD: welfare clearing + price-ordered pairing"),
                       (True, "NEW: volume-first, distance-second pairing")):
        print(f"  {name}")
        matches, total_kw = get_results(build_orders(), match_by_distance=mode)
        print_matches(matches, total_kw)


def main():
    parser = argparse.ArgumentParser(description="Demonstrate MAS4TE matching cases 1-6")
    parser.add_argument(
        "--case", type=int, choices=range(1, 7), metavar="1-6",
        help="Run just one of the six cases (default: all cases)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Additionally show old vs new matching with identical sample bids",
    )
    args = parser.parse_args()

    selected = [c for c in cases() if args.case is None or c[0] == args.case]
    passed = sum(run_case(*case) for case in selected)

    print(f"\n{'=' * 68}")
    print(f"SUMMARY: {passed}/{len(selected)} cases passed")
    if args.compare:
        try:
            compare_old_and_new()
        except Exception as exc:
            print(f"BONUS COMPARISON FAILED: {type(exc).__name__}: {exc}")
            raise SystemExit(1)
    if passed != len(selected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
