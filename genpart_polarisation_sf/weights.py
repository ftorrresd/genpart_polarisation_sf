from __future__ import annotations

import ctypes as ct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


_PACKAGE_DIR = Path(__file__).resolve().parent
_LIB_PATH = _PACKAGE_DIR / "lib" / "libgenpart_polarisation_sf.so"

_BEAM_CHOICES: Mapping[str, int] = {
    "+z": 0,
    "-z": 1,
    "candidate_rapidity": 2,
    "collins_soper": 3,
}

_QUARKONIUM_CONFIGS = {
    "upsilon": (
        np.array([553, 100553, 200553], dtype=np.int32),
        np.array([9.46030, 10.02326, 10.3552], dtype=np.float64),
    ),
    "jpsi": (
        np.array([443], dtype=np.int32),
        np.array([3.0969], dtype=np.float64),
    ),
}

GENPART_BRANCHES = (
    "GenPart_pt",
    "GenPart_eta",
    "GenPart_phi",
    "GenPart_mass",
    "GenPart_pdgId",
    "GenPart_status",
    "GenPart_genPartIdxMother",
)
GENPART_MINIMAL_BRANCHES = tuple(name for name in GENPART_BRANCHES if name != "GenPart_mass")

_SELECTION_FAILURE_STATUSES = {2, 3, 4, 5}

_c_double_p = ct.POINTER(ct.c_double)
_c_int_p = ct.POINTER(ct.c_int)
_lib: Optional[ct.CDLL] = None


@dataclass(frozen=True)
class AngleScaleFactor:
    cos_theta_star: float
    cos_theta1: float
    phi1: float
    scale_factor: float
    status: int = 0


def _load_library() -> ct.CDLL:
    global _lib

    if _lib is not None:
        return _lib

    if not _LIB_PATH.exists():
        raise ImportError(
            f"Compiled library not found at {_LIB_PATH}. "
            "Build it with: cd genpart_polarisation_sf && make"
        )

    lib = ct.CDLL(str(_LIB_PATH))
    lib.compute_genpart_polarisation_sf.argtypes = [
        ct.c_int,
        _c_double_p,
        _c_double_p,
        _c_double_p,
        _c_double_p,
        _c_int_p,
        _c_int_p,
        _c_int_p,
        ct.c_int,
        ct.c_int,
        _c_int_p,
        _c_double_p,
        ct.c_int,
        ct.c_int,
        _c_double_p,
        _c_double_p,
        _c_double_p,
        _c_double_p,
    ]
    lib.compute_genpart_polarisation_sf.restype = ct.c_int

    lib.lookup_polarisation_scale_factor.argtypes = [ct.c_double, ct.c_double, ct.c_int]
    lib.lookup_polarisation_scale_factor.restype = ct.c_double

    lib.genpart_polarisation_sf_error_message.argtypes = [ct.c_int]
    lib.genpart_polarisation_sf_error_message.restype = ct.c_char_p

    _lib = lib
    return lib


def error_message(status: int) -> str:
    msg = _load_library().genpart_polarisation_sf_error_message(int(status))
    return msg.decode("utf-8") if msg else "unknown error"


def _as_float_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return arr


def _as_int_array(values: Sequence[int], name: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.int32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return arr


def _check_same_length(arrays: Iterable[np.ndarray]) -> int:
    lengths = [len(arr) for arr in arrays]
    if not lengths or lengths[0] == 0:
        raise ValueError("GenPart arrays must contain at least one particle")
    if any(length != lengths[0] for length in lengths):
        raise ValueError(f"GenPart arrays have inconsistent lengths: {lengths}")
    return lengths[0]


def _beam_choice_id(beam_choice: Union[str, int]) -> int:
    if isinstance(beam_choice, str):
        try:
            return _BEAM_CHOICES[beam_choice]
        except KeyError as exc:
            choices = ", ".join(sorted(_BEAM_CHOICES))
            raise ValueError(f"Unknown beam_choice '{beam_choice}'. Valid choices: {choices}") from exc
    return int(beam_choice)


def _quarkonium_config(
    quarkonium: Union[str, Tuple[Sequence[int], Sequence[float]]],
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(quarkonium, str):
        try:
            return _QUARKONIUM_CONFIGS[quarkonium]
        except KeyError as exc:
            choices = ", ".join(sorted(_QUARKONIUM_CONFIGS))
            raise ValueError(f"Unknown quarkonium '{quarkonium}'. Valid choices: {choices}") from exc

    pdgs, masses = quarkonium
    pdgs_arr = _as_int_array(pdgs, "quarkonium pdg IDs")
    masses_arr = _as_float_array(masses, "quarkonium masses")
    if len(pdgs_arr) != len(masses_arr):
        raise ValueError("quarkonium pdg IDs and masses must have the same length")
    return pdgs_arr, masses_arr


def _is_branch_collection(value: object) -> bool:
    fields = getattr(value, "fields", None)
    return isinstance(value, Mapping) or bool(fields)


def _branch_names(branches: object) -> set[str]:
    if isinstance(branches, Mapping):
        return set(branches.keys())
    fields = getattr(branches, "fields", None)
    if fields is not None:
        return set(fields)
    raise TypeError("branch collection must be a mapping or an awkward array with fields")


def _branch_value(branches: object, name: str):
    return branches[name]


def _branches_from_mapping(branches: object) -> Tuple[Sequence, Sequence, Sequence, Optional[Sequence], Sequence, Sequence, Sequence]:
    names = _branch_names(branches)
    missing = [name for name in GENPART_MINIMAL_BRANCHES if name not in names]
    if missing:
        raise KeyError(f"Missing GenPart branches: {missing}")
    return (
        _branch_value(branches, "GenPart_pt"),
        _branch_value(branches, "GenPart_eta"),
        _branch_value(branches, "GenPart_phi"),
        _branch_value(branches, "GenPart_mass") if "GenPart_mass" in names else None,
        _branch_value(branches, "GenPart_pdgId"),
        _branch_value(branches, "GenPart_status"),
        _branch_value(branches, "GenPart_genPartIdxMother"),
    )


def compute_event(
    GenPart_pt: Union[Sequence[float], Mapping[str, Sequence[float]]],
    GenPart_eta: Optional[Sequence[float]] = None,
    GenPart_phi: Optional[Sequence[float]] = None,
    GenPart_mass: Optional[Sequence[float]] = None,
    GenPart_pdgId: Optional[Sequence[int]] = None,
    GenPart_status: Optional[Sequence[int]] = None,
    GenPart_genPartIdxMother: Optional[Sequence[int]] = None,
    *,
    parent_pdg: int,
    quarkonium: Union[str, Tuple[Sequence[int], Sequence[float]]] = "upsilon",
    beam_choice: Union[str, int] = "candidate_rapidity",
    signed_phi: bool = True,
    raise_on_error: bool = False,
) -> AngleScaleFactor:
    """Compute angles and the polarisation scale factor for one GenPart event.

    Pass either the NanoAOD ``GenPart_*`` arrays directly or one mapping with
    the keys listed in ``GENPART_BRANCHES``. ``GenPart_mass`` is optional.
    """

    if _is_branch_collection(GenPart_pt):
        (
            GenPart_pt,
            GenPart_eta,
            GenPart_phi,
            GenPart_mass,
            GenPart_pdgId,
            GenPart_status,
            GenPart_genPartIdxMother,
        ) = _branches_from_mapping(GenPart_pt)

    if GenPart_genPartIdxMother is None and GenPart_status is not None and GenPart_pdgId is not None and GenPart_mass is not None:
        GenPart_genPartIdxMother = GenPart_status
        GenPart_status = GenPart_pdgId
        GenPart_pdgId = GenPart_mass
        GenPart_mass = None

    if any(
        branch is None
        for branch in (
            GenPart_eta,
            GenPart_phi,
            GenPart_pdgId,
            GenPart_status,
            GenPart_genPartIdxMother,
        )
    ):
        raise TypeError("compute_event requires GenPart_pt, GenPart_eta, GenPart_phi, GenPart_pdgId, GenPart_status, and GenPart_genPartIdxMother")

    gen_pt_arr = _as_float_array(GenPart_pt, "GenPart_pt")
    gen_eta_arr = _as_float_array(GenPart_eta, "GenPart_eta")
    gen_phi_arr = _as_float_array(GenPart_phi, "GenPart_phi")
    if GenPart_mass is None:
        gen_mass_arr = np.zeros_like(gen_pt_arr, dtype=np.float64)
    else:
        gen_mass_arr = _as_float_array(GenPart_mass, "GenPart_mass")
    gen_pdg_id_arr = _as_int_array(GenPart_pdgId, "GenPart_pdgId")
    gen_status_arr = _as_int_array(GenPart_status, "GenPart_status")
    gen_mother_idx_arr = _as_int_array(GenPart_genPartIdxMother, "GenPart_genPartIdxMother")

    n_gen = _check_same_length(
        [
            gen_pt_arr,
            gen_eta_arr,
            gen_phi_arr,
            gen_mass_arr,
            gen_pdg_id_arr,
            gen_status_arr,
            gen_mother_idx_arr,
        ]
    )

    quarkonium_pdgs, quarkonium_masses = _quarkonium_config(quarkonium)

    out_cos_theta_star = ct.c_double(np.nan)
    out_cos_theta1 = ct.c_double(np.nan)
    out_phi1 = ct.c_double(np.nan)
    out_scale_factor = ct.c_double(np.nan)

    status = _load_library().compute_genpart_polarisation_sf(
        n_gen,
        gen_pt_arr.ctypes.data_as(_c_double_p),
        gen_eta_arr.ctypes.data_as(_c_double_p),
        gen_phi_arr.ctypes.data_as(_c_double_p),
        gen_mass_arr.ctypes.data_as(_c_double_p),
        gen_pdg_id_arr.ctypes.data_as(_c_int_p),
        gen_status_arr.ctypes.data_as(_c_int_p),
        gen_mother_idx_arr.ctypes.data_as(_c_int_p),
        int(parent_pdg),
        len(quarkonium_pdgs),
        quarkonium_pdgs.ctypes.data_as(_c_int_p),
        quarkonium_masses.ctypes.data_as(_c_double_p),
        _beam_choice_id(beam_choice),
        int(bool(signed_phi)),
        ct.byref(out_cos_theta_star),
        ct.byref(out_cos_theta1),
        ct.byref(out_phi1),
        ct.byref(out_scale_factor),
    )

    result = AngleScaleFactor(
        cos_theta_star=out_cos_theta_star.value,
        cos_theta1=out_cos_theta1.value,
        phi1=out_phi1.value,
        scale_factor=out_scale_factor.value,
        status=status,
    )

    if status in _SELECTION_FAILURE_STATUSES:
        result = AngleScaleFactor(
            cos_theta_star=result.cos_theta_star,
            cos_theta1=result.cos_theta1,
            phi1=result.phi1,
            scale_factor=1.0,
            status=status,
        )

    if status != 0 and status not in _SELECTION_FAILURE_STATUSES and raise_on_error:
        raise RuntimeError(f"compute_genpart_polarisation_sf failed with status {status}: {error_message(status)}")

    return result


def compute_many(
    GenPart_pt: Union[Sequence[Sequence[float]], Mapping[str, Sequence[Sequence[float]]]],
    GenPart_eta: Optional[Sequence[Sequence[float]]] = None,
    GenPart_phi: Optional[Sequence[Sequence[float]]] = None,
    GenPart_mass: Optional[Sequence[Sequence[float]]] = None,
    GenPart_pdgId: Optional[Sequence[Sequence[int]]] = None,
    GenPart_status: Optional[Sequence[Sequence[int]]] = None,
    GenPart_genPartIdxMother: Optional[Sequence[Sequence[int]]] = None,
    *,
    parent_pdg: int,
    quarkonium: Union[str, Tuple[Sequence[int], Sequence[float]]] = "upsilon",
    beam_choice: Union[str, int] = "candidate_rapidity",
    signed_phi: bool = True,
    raise_on_error: bool = False,
) -> dict[str, np.ndarray]:
    """Compute angles and scale factors for a sequence of GenPart events.

    Pass either the NanoAOD ``GenPart_*`` branch arrays directly or one mapping,
    for example ``compute_many(events.arrays(GENPART_BRANCHES), ...)``.
    ``GenPart_mass`` is optional.
    Signal muons and the hard photon are selected internally with the same
    GenPart mother-chain logic used in ``plot_angles.C``.
    """

    if _is_branch_collection(GenPart_pt):
        (
            GenPart_pt,
            GenPart_eta,
            GenPart_phi,
            GenPart_mass,
            GenPart_pdgId,
            GenPart_status,
            GenPart_genPartIdxMother,
        ) = _branches_from_mapping(GenPart_pt)

    if GenPart_genPartIdxMother is None and GenPart_status is not None and GenPart_pdgId is not None and GenPart_mass is not None:
        GenPart_genPartIdxMother = GenPart_status
        GenPart_status = GenPart_pdgId
        GenPart_pdgId = GenPart_mass
        GenPart_mass = None

    if any(
        branch is None
        for branch in (
            GenPart_eta,
            GenPart_phi,
            GenPart_pdgId,
            GenPart_status,
            GenPart_genPartIdxMother,
        )
    ):
        raise TypeError("compute_many requires GenPart_pt, GenPart_eta, GenPart_phi, GenPart_pdgId, GenPart_status, and GenPart_genPartIdxMother")

    n_events = len(GenPart_pt)
    input_lengths = [
        len(x)
        for x in (
            GenPart_eta,
            GenPart_phi,
            GenPart_pdgId,
            GenPart_status,
            GenPart_genPartIdxMother,
        )
    ]
    if any(length != n_events for length in input_lengths):
        raise ValueError(f"Event collections have inconsistent lengths: {[n_events, *input_lengths]}")

    cos_theta_star = np.full(n_events, np.nan, dtype=np.float64)
    cos_theta1 = np.full(n_events, np.nan, dtype=np.float64)
    phi1 = np.full(n_events, np.nan, dtype=np.float64)
    scale_factor = np.full(n_events, np.nan, dtype=np.float64)
    status = np.zeros(n_events, dtype=np.int32)

    for idx in range(n_events):
        result = compute_event(
            GenPart_pt[idx],
            GenPart_eta[idx],
            GenPart_phi[idx],
            None if GenPart_mass is None else GenPart_mass[idx],
            GenPart_pdgId[idx],
            GenPart_status[idx],
            GenPart_genPartIdxMother[idx],
            parent_pdg=parent_pdg,
            quarkonium=quarkonium,
            beam_choice=beam_choice,
            signed_phi=signed_phi,
            raise_on_error=raise_on_error,
        )
        cos_theta_star[idx] = result.cos_theta_star
        cos_theta1[idx] = result.cos_theta1
        phi1[idx] = result.phi1
        scale_factor[idx] = result.scale_factor
        status[idx] = result.status

    return {
        "cos_theta_star": cos_theta_star,
        "cos_theta1": cos_theta1,
        "phi1": phi1,
        "scale_factor": scale_factor,
        "status": status,
    }


def lookup_scale_factor(
    cos_theta_star: Union[float, np.ndarray],
    cos_theta1: Union[float, np.ndarray],
    *,
    parent_pdg: int,
) -> Union[float, np.ndarray]:
    """Lookup SF(cos_theta_star) * SF(cos_theta1) from the copied scale-factor table."""

    lib = _load_library()
    cts_arr, ct1_arr = np.broadcast_arrays(cos_theta_star, cos_theta1)
    out = np.empty(cts_arr.shape, dtype=np.float64)

    for index in np.ndindex(cts_arr.shape):
        out[index] = lib.lookup_polarisation_scale_factor(
            float(cts_arr[index]),
            float(ct1_arr[index]),
            int(parent_pdg),
        )

    if out.shape == ():
        return float(out)
    return out


__all__ = [
    "AngleScaleFactor",
    "GENPART_BRANCHES",
    "GENPART_MINIMAL_BRANCHES",
    "compute_event",
    "compute_many",
    "error_message",
    "lookup_scale_factor",
]
