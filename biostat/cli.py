"""Command line interface for common study-design questions."""
from __future__ import annotations

import argparse
import json

from .effects import odds_ratio, proportion_ci, risk_ratio
from .power import minimum_detectable_effect, power_two_sample, sample_size_two_sample


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="biostat", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("size", help="sample size for a target power")
    ps.add_argument("--effect", type=float, required=True)
    ps.add_argument("--power", type=float, default=0.80)
    ps.add_argument("--alpha", type=float, default=0.05)

    pp = sub.add_parser("power", help="power of a given design")
    pp.add_argument("--effect", type=float, required=True)
    pp.add_argument("--n", type=int, required=True)
    pp.add_argument("--alpha", type=float, default=0.05)

    pm = sub.add_parser("mde", help="smallest effect a design could detect")
    pm.add_argument("--n", type=int, required=True)
    pm.add_argument("--power", type=float, default=0.80)
    pm.add_argument("--alpha", type=float, default=0.05)

    po = sub.add_parser("or", help="odds ratio from a 2x2 table")
    po.add_argument("a", type=int)
    po.add_argument("b", type=int)
    po.add_argument("c", type=int)
    po.add_argument("d", type=int)

    pr = sub.add_parser("rr", help="risk ratio")
    pr.add_argument("cases_exposed", type=int)
    pr.add_argument("n_exposed", type=int)
    pr.add_argument("cases_unexposed", type=int)
    pr.add_argument("n_unexposed", type=int)

    pc = sub.add_parser("prop", help="Wilson interval for a proportion")
    pc.add_argument("successes", type=int)
    pc.add_argument("n", type=int)

    args = p.parse_args(argv)

    if args.command == "size":
        print(json.dumps(sample_size_two_sample(args.effect, args.power,
                                                args.alpha).as_dict(), indent=2))
    elif args.command == "power":
        print(json.dumps(power_two_sample(args.effect, args.n,
                                          args.alpha).as_dict(), indent=2))
    elif args.command == "mde":
        mde = minimum_detectable_effect(args.n, args.power, args.alpha)
        print(json.dumps({"n_per_group": args.n, "power": args.power,
                          "minimum_detectable_effect": round(mde, 4)}, indent=2))
    elif args.command == "or":
        print(odds_ratio(args.a, args.b, args.c, args.d))
    elif args.command == "rr":
        print(risk_ratio(args.cases_exposed, args.n_exposed,
                         args.cases_unexposed, args.n_unexposed))
    else:
        print(proportion_ci(args.successes, args.n))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
