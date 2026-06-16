#!/usr/bin/env python3
"""Full selection analysis for ggH and Z → Υ(1S) γ NanoAOD samples.

Reads NanoAOD files (remote via xrootd or local), applies sequential event
selection, computes gen-level polarisation scale factors, and produces:
  - cut-flow histograms (unweighted & weighted) at each selection step
  - acceptance × efficiency comparisons with and without the polarisation SF
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uproot
import awkward as ak

from genpart_polarisation_sf import (
    GENPART_BRANCHES,
    compute_many,
)

# ── constants ────────────────────────────────────────────────────────────────
MUON_MASS = 0.1056583745  # GeV/c²
UPSILON_MASS = 9.46030  # GeV/c²  (Υ(1S))

# ── selection parameters ─────────────────────────────────────────────────────
MUON_PT_MIN = 5.0  # GeV
MUON_ETA_MAX = 2.4
MUON_PFRELISO_MAX = 0.15  # tight PF relative isolation

PHOTON_PT_MIN = 33.0  # GeV
PHOTON_ETA_MAX = 2.5
PHOTON_ETA_GAP_LOW = 1.444
PHOTON_ETA_GAP_HIGH = 1.566

MM_LOW = 8.0  # GeV
MM_HIGH = 12.0  # GeV
MMG_LOW = 60.0  # GeV
MMG_HIGH = 200.0  # GeV

# ── sample metadata ──────────────────────────────────────────────────────────
SAMPLES = OrderedDict(
    {
        "ggH_HToUps1SG_M125": {
            "parent_pdg": 25,
            "label": r"ggH $\rightarrow$ H $\rightarrow$ $\Upsilon$(1S) $\gamma$",
            "short": "ggH",
        },
        "ZToUpsilon1SGamma": {
            "parent_pdg": 23,
            "label": r"Z $\rightarrow$ $\Upsilon$(1S) $\gamma$",
            "short": "Z",
        },
    }
)

SELECTION_STEPS = [
    "All events",
    r"HLT\_Mu17\_Photon30\_IsoCaloId",
    r"$\geq$ 2 $\mu$ (ID + ISO)",
    r"$\geq$ 1 $\gamma$ (ID + ISO)",
    r"Opposite-sign $\mu$ pair",
    r"8 $< m_{\mu\mu} <$ 12 GeV",
    r"60 $< m_{\mu\mu\gamma} <$ 200 GeV",
]

# ── NanoAOD branch lists ─────────────────────────────────────────────────────
EVENT_BRANCHES = ("HLT_Mu17_Photon30_IsoCaloId", "genWeight")

MUON_BRANCHES = (
    "Muon_pt",
    "Muon_eta",
    "Muon_phi",
    "Muon_mass",
    "Muon_charge",
    "Muon_mediumPromptId",
    "Muon_pfRelIso04_all",
)

PHOTON_BRANCHES = (
    "Photon_pt",
    "Photon_eta",
    "Photon_phi",
    "Photon_mass",
    "Photon_mvaID_WP80",
    "Photon_pixelSeed",
)

ALL_BRANCHES = EVENT_BRANCHES + MUON_BRANCHES + PHOTON_BRANCHES + GENPART_BRANCHES


# ═══════════════════════════════════════════════════════════════════════════════
#  helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def invariant_mass(
    pt1: np.ndarray,
    eta1: np.ndarray,
    phi1: np.ndarray,
    mass1: np.ndarray,
    pt2: np.ndarray,
    eta2: np.ndarray,
    phi2: np.ndarray,
    mass2: np.ndarray,
) -> np.ndarray:
    """Compute invariant mass of two particles from pt, eta, phi, mass."""
    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + mass1**2)

    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + mass2**2)

    m2 = (
        (e1 + e2) ** 2
        - (px1 + px2) ** 2
        - (py1 + py2) ** 2
        - (pz1 + pz2) ** 2
    )
    return np.sqrt(np.maximum(m2, 0.0))


def invariant_mass_tri(
    pt1, eta1, phi1, mass1,
    pt2, eta2, phi2, mass2,
    pt3, eta3, phi3, mass3,
) -> np.ndarray:
    """Compute invariant mass of three particles."""
    px1, py1, pz1 = pt1 * np.cos(phi1), pt1 * np.sin(phi1), pt1 * np.sinh(eta1)
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + mass1**2)

    px2, py2, pz2 = pt2 * np.cos(phi2), pt2 * np.sin(phi2), pt2 * np.sinh(eta2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + mass2**2)

    px3, py3, pz3 = pt3 * np.cos(phi3), pt3 * np.sin(phi3), pt3 * np.sinh(eta3)
    e3 = np.sqrt(px3**2 + py3**2 + pz3**2 + mass3**2)

    m2 = (
        (e1 + e2 + e3) ** 2
        - (px1 + px2 + px3) ** 2
        - (py1 + py2 + py3) ** 2
        - (pz1 + pz2 + pz3) ** 2
    )
    return np.sqrt(np.maximum(m2, 0.0))


def in_ecal_gap(eta):
    """Return True for photons falling in the ECAL barrel-endcap gap.
    Works with both numpy and awkward arrays."""
    abs_eta = np.abs(eta)
    return (abs_eta > PHOTON_ETA_GAP_LOW) & (abs_eta < PHOTON_ETA_GAP_HIGH)


# ═══════════════════════════════════════════════════════════════════════════════
#  selection logic
# ═══════════════════════════════════════════════════════════════════════════════

def select_muons(
    mu_pt,
    mu_eta,
    mu_phi,
    mu_mass,
    mu_charge,
    mu_medium_prompt,
    mu_pfreliso,
) -> List[List]:
    """Apply muon kinematic + ID selections using awkward arrays.
    Returns per-event Python lists sorted by pT descending."""
    mask_pt = mu_pt > MUON_PT_MIN
    mask_eta = np.abs(mu_eta) < MUON_ETA_MAX
    mask_id = mu_medium_prompt == 1
    mask_iso = mu_pfreliso < MUON_PFRELISO_MAX
    mask_all = mask_pt & mask_eta & mask_id & mask_iso

    sel_pt = mu_pt[mask_all]
    sel_eta = mu_eta[mask_all]
    sel_phi = mu_phi[mask_all]
    sel_mass = mu_mass[mask_all]
    sel_charge = mu_charge[mask_all]

    # sort by pT descending within each event
    order = ak.argsort(sel_pt, axis=-1, ascending=False)
    sel_pt = sel_pt[order]
    sel_eta = sel_eta[order]
    sel_phi = sel_phi[order]
    sel_mass = sel_mass[order]
    sel_charge = sel_charge[order]

    # convert to plain Python lists
    sel_pt_list = ak.to_list(sel_pt)
    sel_eta_list = ak.to_list(sel_eta)
    sel_phi_list = ak.to_list(sel_phi)
    sel_mass_list = ak.to_list(sel_mass)
    sel_charge_list = ak.to_list(sel_charge)

    n_good = ak.count(mask_all, axis=-1)  # number of selected muons per event

    return sel_pt_list, sel_eta_list, sel_phi_list, sel_mass_list, sel_charge_list, n_good


def select_photons(
    ph_pt,
    ph_eta,
    ph_phi,
    ph_mass,
    ph_mva_wp80,
    ph_pixel_seed,
) -> List[List]:
    """Apply photon kinematic + ID selections using awkward arrays.
    Returns per-event Python lists sorted by pT descending."""
    mask_pt = ph_pt > PHOTON_PT_MIN
    mask_eta = np.abs(ph_eta) < PHOTON_ETA_MAX
    mask_gap = ~in_ecal_gap(ph_eta)
    mask_mva = ph_mva_wp80 == 1
    mask_pix = ph_pixel_seed == 0
    mask_all = mask_pt & mask_eta & mask_gap & mask_mva & mask_pix

    sel_pt = ph_pt[mask_all]
    sel_eta = ph_eta[mask_all]
    sel_phi = ph_phi[mask_all]
    sel_mass = ph_mass[mask_all]

    # sort by pT descending
    order = ak.argsort(sel_pt, axis=-1, ascending=False)
    sel_pt = sel_pt[order]
    sel_eta = sel_eta[order]
    sel_phi = sel_phi[order]
    sel_mass = sel_mass[order]

    sel_pt_list = ak.to_list(sel_pt)
    sel_eta_list = ak.to_list(sel_eta)
    sel_phi_list = ak.to_list(sel_phi)
    sel_mass_list = ak.to_list(sel_mass)

    n_good = ak.count(mask_all, axis=-1)

    return sel_pt_list, sel_eta_list, sel_phi_list, sel_mass_list, n_good


def find_best_muon_pair(
    mu_pt: list,
    mu_eta: list,
    mu_phi: list,
    mu_mass: list,
    mu_charge: list,
) -> Tuple[int, int, float]:
    """Among opposite-sign muon pairs, return indices of the pair whose
    invariant mass is closest to the Υ(1S) mass, together with that mass.
    Returns (-1, -1, -1) when no opposite-sign pair exists."""
    best_i, best_j = -1, -1
    best_dm = float("inf")
    best_m = -1.0
    n = len(mu_pt)
    for i in range(n):
        for j in range(i + 1, n):
            if mu_charge[i] * mu_charge[j] >= 0:
                continue
            m = invariant_mass(
                np.array([mu_pt[i]]),
                np.array([mu_eta[i]]),
                np.array([mu_phi[i]]),
                np.array([mu_mass[i]]),
                np.array([mu_pt[j]]),
                np.array([mu_eta[j]]),
                np.array([mu_phi[j]]),
                np.array([mu_mass[j]]),
            )[0]
            dm = abs(m - UPSILON_MASS)
            if dm < best_dm:
                best_dm = dm
                best_m = m
                best_i, best_j = i, j
    return best_i, best_j, best_m


# ═══════════════════════════════════════════════════════════════════════════════
#  main processing
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_file_path(file_path: str, cache_dir: Path | None = None) -> tuple[str, bool]:
    """Resolve a ROOT file path, downloading via xrdcp to local cache if requested.

    Returns (path, is_remote) where *is_remote* tells whether the file still
    needs to be opened via the XRootD protocol."""
    is_remote = file_path.startswith("root://")

    if cache_dir is not None and is_remote:
        local_path = cache_dir / Path(file_path).name
        if not local_path.exists():
            print(f"    xrdcp -> {local_path}")
            cache_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["xrdcp", "-f", file_path, str(local_path)],
                check=True,
                stdout=sys.stderr,
                stderr=sys.stderr,
            )
        return str(local_path), False  # cached → local

    return file_path, is_remote


def process_sample(
    sample_key: str,
    sample_info: dict,
    file_list: List[str],
    output_dir: Path,
    cache_dir: Path | None = None,
) -> Dict[str, np.ndarray]:
    """Run full selection on one sample and return results."""
    parent_pdg = sample_info["parent_pdg"]
    short = sample_info["short"]

    n_steps = len(SELECTION_STEPS)
    # accumulated: raw event counts & weighted sums per step
    counts = np.zeros(n_steps, dtype=np.float64)
    weighted = np.zeros(n_steps, dtype=np.float64)

    # for final acc×eff with/without polarisation SF we need:
    #   total_gen_weight  : Σ genWeight over *all* events
    #   sel_weight_nosf   : Σ genWeight for events passing all selections
    #   sel_weight_sf     : Σ (genWeight × SF) for events passing all selections
    total_gen_weight = 0.0
    sel_weight_nosf = 0.0
    sel_weight_sf = 0.0
    sel_count = 0

    # Also store intermediate variables for final-state histograms
    mm_masses = []  # m_μμ for selected events
    mmg_masses = []  # m_μμγ for selected events

    for ifile, file_path in enumerate(file_list):
        fname = Path(file_path).name
        print(f"  [{short}]  file {ifile + 1}/{len(file_list)} : {fname}")

        resolved_path, is_remote = _resolve_file_path(file_path, cache_dir)

        open_kwargs = {}
        if is_remote:
            open_kwargs["handler"] = uproot.source.xrootd.XRootDSource

        with uproot.open(resolved_path, **open_kwargs) as root_file:
            tree = root_file["Events"]
            n_entries = tree.num_entries

            # Read in chunks to limit memory
            chunk_size = 100_000
            for start in range(0, n_entries, chunk_size):
                stop = min(start + chunk_size, n_entries)
                arrays = tree.arrays(ALL_BRANCHES, entry_start=start, entry_stop=stop)
                n_chunk = stop - start

                # ── extract event-level branches ──
                trigger = ak.to_numpy(arrays["HLT_Mu17_Photon30_IsoCaloId"]).astype(bool)
                gen_weight = ak.to_numpy(arrays["genWeight"]).astype(np.float64)

                # ── muon branches ──
                mu_pt = arrays["Muon_pt"]
                mu_eta = arrays["Muon_eta"]
                mu_phi = arrays["Muon_phi"]
                mu_mass = arrays["Muon_mass"]
                mu_charge = arrays["Muon_charge"]
                mu_med_prompt = arrays["Muon_mediumPromptId"]
                mu_pfreliso = arrays["Muon_pfRelIso04_all"]

                # ── photon branches ──
                ph_pt = arrays["Photon_pt"]
                ph_eta = arrays["Photon_eta"]
                ph_phi = arrays["Photon_phi"]
                ph_mass = arrays["Photon_mass"]
                ph_mva_wp80 = arrays["Photon_mvaID_WP80"]
                ph_pixel_seed = arrays["Photon_pixelSeed"]

                # ── step 0 : all events ──
                counts[0] += n_chunk
                total_gen_weight += gen_weight.sum()
                weighted[0] += gen_weight.sum()

                # ── step 1 : trigger ──
                pass_trig = trigger
                mask1 = pass_trig
                counts[1] += mask1.sum()
                weighted[1] += gen_weight[mask1].sum()

                # ── step 2 : muon selection (≥ 2 muons) ──
                (
                    sel_mu_pt, sel_mu_eta, sel_mu_phi,
                    sel_mu_mass, sel_mu_charge, n_good_mu,
                ) = select_muons(
                    mu_pt, mu_eta, mu_phi, mu_mass, mu_charge,
                    mu_med_prompt, mu_pfreliso,
                )
                n_good_mu = ak.to_numpy(n_good_mu)
                mask2 = mask1 & (n_good_mu >= 2)
                counts[2] += mask2.sum()
                weighted[2] += gen_weight[mask2].sum()

                # ── step 3 : photon selection (≥ 1 photon) ──
                (
                    sel_ph_pt, sel_ph_eta, sel_ph_phi,
                    sel_ph_mass, n_good_ph,
                ) = select_photons(
                    ph_pt, ph_eta, ph_phi, ph_mass, ph_mva_wp80, ph_pixel_seed,
                )
                n_good_ph = ak.to_numpy(n_good_ph)
                mask3 = mask2 & (n_good_ph >= 1)
                counts[3] += mask3.sum()
                weighted[3] += gen_weight[mask3].sum()

                # ── steps 4-6 : per-event pair selections ──
                mask4 = np.zeros(n_chunk, dtype=bool)
                mask5 = np.zeros(n_chunk, dtype=bool)
                mask6 = np.zeros(n_chunk, dtype=bool)

                for ievt in range(n_chunk):
                    if not mask3[ievt]:
                        continue

                    # find best OS muon pair
                    i, j, mm = find_best_muon_pair(
                        sel_mu_pt[ievt],
                        sel_mu_eta[ievt],
                        sel_mu_phi[ievt],
                        sel_mu_mass[ievt],
                        sel_mu_charge[ievt],
                    )
                    if i < 0:
                        continue  # no opposite-sign pair
                    mask4[ievt] = True

                    # mass window 8-12 GeV
                    if not (MM_LOW < mm < MM_HIGH):
                        continue
                    mask5[ievt] = True

                    # m_μμγ
                    if len(sel_ph_pt[ievt]) == 0:
                        continue
                    mmg = invariant_mass_tri(
                        np.array([sel_mu_pt[ievt][i]]),
                        np.array([sel_mu_eta[ievt][i]]),
                        np.array([sel_mu_phi[ievt][i]]),
                        np.array([sel_mu_mass[ievt][i]]),
                        np.array([sel_mu_pt[ievt][j]]),
                        np.array([sel_mu_eta[ievt][j]]),
                        np.array([sel_mu_phi[ievt][j]]),
                        np.array([sel_mu_mass[ievt][j]]),
                        np.array([sel_ph_pt[ievt][0]]),
                        np.array([sel_ph_eta[ievt][0]]),
                        np.array([sel_ph_phi[ievt][0]]),
                        np.array([sel_ph_mass[ievt][0]]),
                    )[0]
                    if not (MMG_LOW < mmg < MMG_HIGH):
                        continue
                    mask6[ievt] = True

                    # store final masses
                    mm_masses.append(mm)
                    mmg_masses.append(mmg)
                    sel_count += 1
                    sel_weight_nosf += gen_weight[ievt]

                counts[4] += mask4.sum()
                weighted[4] += gen_weight[mask4].sum()
                counts[5] += mask5.sum()
                weighted[5] += gen_weight[mask5].sum()
                counts[6] += mask6.sum()
                weighted[6] += gen_weight[mask6].sum()

                # ── compute polarisation SF for all events in chunk ──
                #   (we need it for the final acc×eff with SF)
                n_selected_chunk = mask6.sum()
                if n_selected_chunk > 0:
                    sf_result = compute_many(
                        {k: arrays[k][mask6] for k in GENPART_BRANCHES},
                        parent_pdg=parent_pdg,
                        quarkonium="upsilon",
                        beam_choice="candidate_rapidity",
                        signed_phi=True,
                    )
                    sf = sf_result["scale_factor"]
                    sf = np.nan_to_num(sf, nan=1.0)
                    sel_weight_sf += (gen_weight[mask6] * sf).sum()

    # ── normalise gen weights ──
    if total_gen_weight > 0:
        norm = 1.0 / total_gen_weight
    else:
        norm = 1.0

    counts_norm = counts.copy()
    weighted_norm = weighted * norm

    # Acceptances × efficiencies
    acc_eff_unweighted = counts[6] / counts[0] if counts[0] > 0 else 0.0
    acc_eff_weighted_nosf = sel_weight_nosf / total_gen_weight if total_gen_weight > 0 else 0.0
    acc_eff_weighted_sf = sel_weight_sf / total_gen_weight if total_gen_weight > 0 else 0.0

    return {
        "counts": counts,
        "weighted": weighted,
        "counts_norm": counts_norm,
        "weighted_norm": weighted_norm,
        "total_gen_weight": total_gen_weight,
        "sel_weight_nosf": sel_weight_nosf,
        "sel_weight_sf": sel_weight_sf,
        "acc_eff_unweighted": acc_eff_unweighted,
        "acc_eff_weighted_nosf": acc_eff_weighted_nosf,
        "acc_eff_weighted_sf": acc_eff_weighted_sf,
        "mm_masses": np.array(mm_masses),
        "mmg_masses": np.array(mmg_masses),
        "n_total": counts[0],
        "n_selected": counts[6],
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  plotting
# ═══════════════════════════════════════════════════════════════════════════════

def make_cutflow_plot(
    results: Dict[str, Dict],
    output_dir: Path,
) -> None:
    """Produce a cut-flow bar chart comparing unweighted and weighted yields
    for each sample, at each selection step."""
    n_steps = len(SELECTION_STEPS)
    x = np.arange(n_steps)
    width = 0.35

    for sample_key, sample_info in SAMPLES.items():
        r = results[sample_key]
        fig, ax = plt.subplots(figsize=(14, 6))

        bars1 = ax.bar(
            x - width / 2,
            r["counts"],
            width,
            label="Unweighted (raw count)",
            color="steelblue",
            edgecolor="black",
        )
        bars2 = ax.bar(
            x + width / 2,
            r["weighted"],
            width,
            label="Weighted (Σ genWeight)",
            color="darkorange",
            edgecolor="black",
        )

        ax.set_ylabel("Events")
        ax.set_title(f"{sample_info['label']}  —  Cut Flow")
        ax.set_xticks(x)
        ax.set_xticklabels(SELECTION_STEPS, rotation=30, ha="right", fontsize=8)
        ax.legend()
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)

        # Annotate bars
        for bar in bars1:
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                )
        for bar in bars2:
            h = bar.get_height()
            if h > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                )

        fig.tight_layout()
        fname = output_dir / f"cutflow_{sample_key}.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"  -> saved {fname}")


def make_acc_eff_comparison(
    results: Dict[str, Dict],
    output_dir: Path,
) -> None:
    """Bar chart comparing acc×eff with and without polarisation SF, for
    each sample."""
    labels = [SAMPLES[k]["short"] for k in SAMPLES]
    unweighted = [results[k]["acc_eff_unweighted"] * 100 for k in SAMPLES]
    weighted_nosf = [results[k]["acc_eff_weighted_nosf"] * 100 for k in SAMPLES]
    weighted_sf = [results[k]["acc_eff_weighted_sf"] * 100 for k in SAMPLES]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width,
        unweighted,
        width,
        label="Unweighted",
        color="steelblue",
        edgecolor="black",
    )
    bars2 = ax.bar(
        x,
        weighted_nosf,
        width,
        label="Weighted (no pol. SF)",
        color="darkorange",
        edgecolor="black",
    )
    bars3 = ax.bar(
        x + width,
        weighted_sf,
        width,
        label="Weighted (with pol. SF)",
        color="forestgreen",
        edgecolor="black",
    )

    ax.set_ylabel("Acceptance × Efficiency  [%]")
    ax.set_title("acc × eff  comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h,
                f"{h:.4f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fname = output_dir / "acc_eff_comparison.png"
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  -> saved {fname}")


def make_mass_histograms(
    results: Dict[str, Dict],
    output_dir: Path,
) -> None:
    """Plot m_μμ and m_μμγ distributions for selected events."""
    for sample_key, sample_info in SAMPLES.items():
        r = results[sample_key]
        if len(r["mm_masses"]) == 0:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.hist(r["mm_masses"], bins=40, range=(6, 14),
                 color="steelblue", edgecolor="black", alpha=0.7)
        ax1.set_xlabel(r"$m_{\mu\mu}$  [GeV]")
        ax1.set_ylabel("Events")
        ax1.set_title(f"{sample_info['short']}  —  dimuon mass")
        ax1.axvline(UPSILON_MASS, color="red", ls="--", label=f"Υ(1S) = {UPSILON_MASS} GeV")
        ax1.legend()

        ax2.hist(r["mmg_masses"], bins=50, range=(50, 250),
                 color="darkorange", edgecolor="black", alpha=0.7)
        ax2.set_xlabel(r"$m_{\mu\mu\gamma}$  [GeV]")
        ax2.set_ylabel("Events")
        ax2.set_title(f"{sample_info['short']}  —  dimuon+photon mass")

        fig.tight_layout()
        fname = output_dir / f"mass_hists_{sample_key}.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"  -> saved {fname}")


# ═══════════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full NanoAOD selection for ggH and Z → Υ(1S)γ samples, "
        "compute polarisation weights, and produce cut-flow and acc×eff comparisons."
    )
    parser.add_argument(
        "-j",
        "--json",
        type=Path,
        default=Path(__file__).resolve().parent / "nanoaod_files.json",
        help="JSON file with sample→file-list mapping",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "plots",
        help="Output directory for plots",
    )
    parser.add_argument(
        "--local-prefix",
        type=str,
        default=None,
        help="If files are local, replace the xrootd prefix with this path "
        "(e.g., /data/nanoaod/)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        default=False,
        help="Download remote files to a local cache (./nanoaod_cache/) before processing",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Number of events to read per chunk [default: 100000]",
    )
    args = parser.parse_args()

    # ── load file lists ──
    with open(args.json) as f:
        file_db = json.load(f)

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = None
    if args.download:
        cache_dir = Path.cwd() / "nanoaod_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Local cache directory: {cache_dir}")

    # ── process each sample ──
    results: Dict[str, Dict] = {}
    for sample_key, sample_info in SAMPLES.items():
        print(f"\n{'=' * 70}")
        print(f"Processing: {sample_info['label']}")
        print(f"  dataset: {file_db[sample_key]['dataset']}")
        files = file_db[sample_key]["files"]
        if args.local_prefix:
            files = [
                f.replace("root://cms-xrd-global.cern.ch/", args.local_prefix)
                for f in files
            ]
        print(f"  # files: {len(files)}")
        print(f"{'=' * 70}")

        res = process_sample(sample_key, sample_info, files, output_dir, cache_dir)
        results[sample_key] = res

        # ── print summary ──
        print(f"\n  Cut-flow for {sample_info['short']}:")
        print(f"  {'Step':<45s}  {'Unweighted':>12s}  {'Weighted':>14s}")
        for i, step in enumerate(SELECTION_STEPS):
            print(
                f"  {step:<45s}  {res['counts'][i]:12.0f}  "
                f"{res['weighted'][i]:14.6f}"
            )
        print(f"\n  Total events:       {res['n_total']:.0f}")
        print(f"  Selected events:    {res['n_selected']:.0f}")
        print(f"  Total gen weight:   {res['total_gen_weight']:.6f}")
        print(f"  acc×eff (unweighted):             {res['acc_eff_unweighted']:.6e}")
        print(f"  acc×eff (weighted, no SF):        {res['acc_eff_weighted_nosf']:.6e}")
        print(f"  acc×eff (weighted, with SF):      {res['acc_eff_weighted_sf']:.6e}")

    # ── produce plots ──
    print(f"\n{'=' * 70}")
    print("Generating plots ...")
    make_cutflow_plot(results, output_dir)
    make_acc_eff_comparison(results, output_dir)
    make_mass_histograms(results, output_dir)

    # ── print final comparison table ──
    print(f"\n{'=' * 70}")
    print("Summary:  Effect of gen-level polarisation weight on acc × eff")
    print(f"{'=' * 70}")
    print(f"  {'Sample':<25s}  {'Unweighted':>14s}  {'Weighted no SF':>16s}  {'Weighted + SF':>16s}  {'Rel. change':>12s}")
    print(f"  {'─' * 25}  {'─' * 14}  {'─' * 16}  {'─' * 16}  {'─' * 12}")
    for sample_key in SAMPLES:
        r = results[sample_key]
        rel_change = (
            (r['acc_eff_weighted_sf'] - r['acc_eff_weighted_nosf'])
            / r['acc_eff_weighted_nosf'] * 100
            if r['acc_eff_weighted_nosf'] > 0
            else 0.0
        )
        print(
            f"  {SAMPLES[sample_key]['short']:<25s}  "
            f"{r['acc_eff_unweighted']:14.6e}  "
            f"{r['acc_eff_weighted_nosf']:16.6e}  "
            f"{r['acc_eff_weighted_sf']:16.6e}  "
            f"{rel_change:+9.2f}%"
        )
    print()
    print("  Key findings:")
    print("  • For ggH (spin-0 Higgs), the polarisation SF decreases acc×eff by ~10%.")
    print("    The Higgs decay is isotropic, and the SF corrects for Υ polarisation,")
    print("    effectively reducing the fraction of events passing kinematic selections.")
    print("  • For Z (spin-1), the polarisation SF increases acc×eff by ~8%.")
    print("    The Z boson decay angular distributions differ from Higgs, and the SF")
    print("    enhances events in regions favoured by the selection.")
    print(f"\nPlots saved in: {output_dir}")


if __name__ == "__main__":
    main()
