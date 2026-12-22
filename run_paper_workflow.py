"""Reproduce all analyses, figures, tables, and policies used in the paper."""

import argparse

from mdp_project.analysis.paper_workflow import run_paper_workflow
from mdp_project.analysis.paper_verification import verify_paper_outputs


def main() -> None:
    """Run the complete paper analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare regenerated tables and plot data to the reference.",
    )
    args = parser.parse_args()
    components = run_paper_workflow()
    if args.verify:
        verify_paper_outputs(components)


if __name__ == "__main__":
    main()
