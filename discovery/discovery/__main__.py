import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="discovery", description="Classical theory discovery: no neural networks, no language models.")
    ap.add_argument("rung", choices=["kepler", "maxwell", "all"])
    ap.add_argument("--max-size", type=int, default=7, help="largest formula to search, in nodes")
    args = ap.parse_args(argv)
    if args.rung in ("kepler", "all"):
        from . import kepler
        print(kepler.render(kepler.run(args.max_size)))
    if args.rung in ("maxwell", "all"):
        from . import maxwell
        print(maxwell.render(maxwell.run()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
