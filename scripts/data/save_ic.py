#!/usr/bin/env python
"""Save the best fit of a minimizer result as the package's global IC file.

The file goes to ``cup1d/data/ics/{data_label}_{emulator_label}[_{variation}]_ic_global.npy``
(the one the configuration of the result reads), so later minimizations of
that configuration, e.g. on NERSC, start from this best fit. Commit the file
to share it.

    python scripts/data/save_ic.py $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N
"""

import argparse
from pathlib import Path

from cup1d.inference import Analysis
from cup1d.utils.ic_files import get_ic_path


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="chain_N folder or its minimizer_results.npy")
    parser.add_argument("--output", default=None,
                        help="destination .npy (default: the configuration's file under data/ics)")
    return parser.parse_args()


def main():
    """Write the IC file of a minimizer result."""
    arguments = parse_arguments()
    results = Path(arguments.results)
    if results.is_dir():
        results = results / "minimizer_results.npy"
    if not results.is_file():
        raise FileNotFoundError(f"No minimizer result at {results}")

    analysis = Analysis.from_results(results)
    args = analysis.args
    output = Path(arguments.output) if arguments.output else get_ic_path(
        args.data_label, args.emulator_label, "global", getattr(args, "name_variation", None))
    if output.exists():
        print(f"Replacing {output} (the previous version stays in git)")
    analysis.save_global_ic(output)
    print(f"Saved the best fit of {results} (chi2 = {analysis.fitter.mle_chi2:.2f}) "
          f"as initial conditions: {output}")


if __name__ == "__main__":
    main()
