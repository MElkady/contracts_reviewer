"""Seed the legal playbook from a JSON rules file."""

import sys

from contract_reviewer.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["seed-playbook", *sys.argv[1:]]))
