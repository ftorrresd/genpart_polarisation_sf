#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import uproot

from genpart_polarisation_sf import (
    GENPART_BRANCHES,
    GENPART_MINIMAL_BRANCHES,
    compute_many,
    error_message,
)


REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLES = {
    "Z": {
        "parent_pdg": 23,
        "path": REPO_ROOT / "data" / "ZUpsilon1SGammarun2018",
    },
    "H": {
        "parent_pdg": 25,
        "path": REPO_ROOT / "data" / "ggH_HToUps1SG_run2018",
    },
}


def first_root_file(directory: Path) -> Path:
    files = sorted(directory.glob("*.root"))
    if not files:
        raise FileNotFoundError(f"No ROOT files found in {directory}")
    return files[0]


def branches_to_read(tree) -> tuple[str, ...]:
    available = set(tree.keys())
    if "GenPart_mass" in available:
        return GENPART_BRANCHES
    return GENPART_MINIMAL_BRANCHES


def process_sample(label: str, file_path: Path, parent_pdg: int, n_events: int) -> None:
    with uproot.open(file_path) as root_file:
        tree = root_file["Events"]
        branches = branches_to_read(tree)
        arrays = tree.arrays(branches, entry_stop=n_events)

    out = compute_many(
        arrays,
        parent_pdg=parent_pdg,
        quarkonium="upsilon",
        beam_choice="candidate_rapidity",
        signed_phi=True,
    )

    print(f"\n{label} sample")
    print(f"  file: {file_path}")
    print(f"  events read: {len(out['status'])}")
    print("  idx  status  scale_factor  cos_theta_star  cos_theta1  phi1")

    for idx in range(len(out["status"])):
        status = int(out["status"][idx])
        print(
            f"  {idx:3d}  {status:6d}  "
            f"{out['scale_factor'][idx]:12.6f}  "
            f"{out['cos_theta_star'][idx]:14.6f}  "
            f"{out['cos_theta1'][idx]:10.6f}  "
            f"{out['phi1'][idx]:10.6f}"
        )
        if status != 0:
            print(f"       status {status}: {error_message(status)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read one local Z and one local H NanoAOD signal file and compute polarisation scale factors."
    )
    parser.add_argument(
        "-n",
        "--events",
        type=int,
        default=5,
        help="Number of events to read from each file [default: 5]",
    )
    args = parser.parse_args()

    for label, config in SAMPLES.items():
        file_path = first_root_file(config["path"])
        process_sample(label, file_path, config["parent_pdg"], args.events)


if __name__ == "__main__":
    main()
