"""Local CLI for running the LangGraph workflow without the ADK shell."""

from __future__ import annotations

import argparse
import json
import sys

from .graph import run_agent_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Google ADK AIOps workflow.")
    parser.add_argument("prompt", help="Operational question or incident context.")
    args = parser.parse_args(argv)

    result = run_agent_workflow(args.prompt)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
