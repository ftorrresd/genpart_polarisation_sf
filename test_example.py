#!/usr/bin/env python3
import numpy as np

from genpart_polarisation_sf import (
    GENPART_BRANCHES,
    GENPART_MINIMAL_BRANCHES,
    compute_event,
    compute_many,
    error_message,
    lookup_scale_factor,
)


def toy_event():
    # Indices:
    #   0: Z parent
    #   1: Upsilon parent of the muons
    #   2: hard photon from Z
    #   3: mu+
    #   4: mu-
    return {
        "GenPart_pt": np.array([38.0, 28.0, 35.0, 20.0, 18.0], dtype=np.float64),
        "GenPart_eta": np.array([0.20, 0.10, -0.30, 0.40, -0.20], dtype=np.float64),
        "GenPart_phi": np.array([0.10, 0.50, -1.00, 0.20, 2.70], dtype=np.float64),
        "GenPart_mass": np.array([91.1876, 9.46030, 0.0, 0.1056583745, 0.1056583745], dtype=np.float64),
        "GenPart_pdgId": np.array([23, 553, 22, -13, 13], dtype=np.int32),
        "GenPart_status": np.array([22, 22, 1, 1, 1], dtype=np.int32),
        "GenPart_genPartIdxMother": np.array([-1, 0, 0, 1, 1], dtype=np.int32),
    }


def background_event():
    # Deliberately has no hard photon from the Z parent. The module should
    # leave angles as NaN and return a neutral scale factor of 1.0.
    return {
        "GenPart_pt": np.array([38.0, 28.0, 20.0, 18.0], dtype=np.float64),
        "GenPart_eta": np.array([0.20, 0.10, 0.40, -0.20], dtype=np.float64),
        "GenPart_phi": np.array([0.10, 0.50, 0.20, 2.70], dtype=np.float64),
        "GenPart_mass": np.array([91.1876, 9.46030, 0.1056583745, 0.1056583745], dtype=np.float64),
        "GenPart_pdgId": np.array([23, 553, -13, 13], dtype=np.int32),
        "GenPart_status": np.array([22, 22, 1, 1], dtype=np.int32),
        "GenPart_genPartIdxMother": np.array([-1, 0, 1, 1], dtype=np.int32),
    }


def main():
    event = toy_event()

    result = compute_event(
        event,
        parent_pdg=23,
        quarkonium="upsilon",
        beam_choice="candidate_rapidity",
        signed_phi=True,
    )

    print("Single event")
    print(f"  status          = {result.status} ({error_message(result.status)})")
    print(f"  cos_theta_star  = {result.cos_theta_star:.8f}")
    print(f"  cos_theta1      = {result.cos_theta1:.8f}")
    print(f"  phi1            = {result.phi1:.8f}")
    print(f"  scale_factor    = {result.scale_factor:.8f}")

    sf_check = lookup_scale_factor(result.cos_theta_star, result.cos_theta1, parent_pdg=23)
    print(f"  lookup check    = {sf_check:.8f}")

    result_no_mass = compute_event(
        {name: event[name] for name in GENPART_MINIMAL_BRANCHES},
        parent_pdg=23,
        quarkonium="upsilon",
        beam_choice="candidate_rapidity",
        signed_phi=True,
    )
    print(f"  no-mass SF      = {result_no_mass.scale_factor:.8f}")

    background = background_event()
    events = {name: [event[name], background[name]] for name in GENPART_MINIMAL_BRANCHES}
    many = compute_many(
        events,
        parent_pdg=23,
        quarkonium="upsilon",
        beam_choice="candidate_rapidity",
        signed_phi=True,
    )

    print("\nTwo-event batch with one missing-photon event")
    for key, value in many.items():
        print(f"  {key:16s} = {value}")


if __name__ == "__main__":
    main()
