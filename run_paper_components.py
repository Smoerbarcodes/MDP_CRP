"""Reproduce selected paper analyses and any prerequisites."""

import argparse

from mdp_project.analysis.paper_verification import verify_paper_outputs
from mdp_project.analysis.paper_workflow import COMPONENTS, run_paper_workflow


def main() -> None:
    """Run the requested paper components."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", nargs="+", choices=tuple(COMPONENTS))
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare regenerated tables and plot data to the reference.",
    )
    args = parser.parse_args()
    components = run_paper_workflow(args.components)
    if args.verify:
        verify_paper_outputs(components)


if __name__ == "__main__":
    main()
