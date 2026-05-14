#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "TLorentzVector.h"

#include "scale_factors.h"

extern "C" int compute_angles_root(
    double mup_px, double mup_py, double mup_pz, double mup_E,
    double mum_px, double mum_py, double mum_pz, double mum_E,
    double pho_px, double pho_py, double pho_pz, double pho_E,
    int beam_choice,
    int signed_phi,
    double* out_cos_theta_star,
    double* out_cos_theta1,
    double* out_phi1
);

namespace {

struct SelectedParticles {
    TLorentzVector mu_plus_prefsr;
    TLorentzVector mu_minus_prefsr;
    TLorentzVector photon;
};

void set_nan(double* a, double* b, double* c, double* d) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (a) *a = nan;
    if (b) *b = nan;
    if (c) *c = nan;
    if (d) *d = nan;
}

double particle_mass(int pdg_id, double gen_mass) {
    if (std::isfinite(gen_mass) && gen_mass > 1e-6) return gen_mass;

    const int apdg = std::abs(pdg_id);
    if (apdg == 11 || apdg == 13) return 0.1056583745;
    if (apdg == 15) return 1.77686;
    return 0.0;
}

TLorentzVector pt_eta_phi_m_to_4vec(double pt, double eta, double phi, double mass) {
    TLorentzVector out;
    out.SetPtEtaPhiM(pt, eta, phi, mass);
    return out;
}

bool is_quarkonium(int pdg_id, const std::vector<int>& quarkonium_pdgs) {
    for (int quarkonium_pdg : quarkonium_pdgs) {
        if (pdg_id == quarkonium_pdg) return true;
    }
    return false;
}

int find_ancestor_if(
    int idx,
    int n_gen,
    const int* gen_pdg_id,
    const int* gen_mother_idx,
    const std::function<bool(int)>& predicate,
    int max_depth = 30
) {
    for (int depth = 0; depth < max_depth; ++depth) {
        const int mother = gen_mother_idx[idx];
        if (mother < 0 || mother >= n_gen || mother == idx) return -1;
        if (predicate(gen_pdg_id[mother])) return mother;
        idx = mother;
    }
    return -1;
}

int find_ancestor(
    int idx,
    int target_pdg,
    int n_gen,
    const int* gen_pdg_id,
    const int* gen_mother_idx
) {
    return find_ancestor_if(
        idx,
        n_gen,
        gen_pdg_id,
        gen_mother_idx,
        [target_pdg](int pdg_id) { return pdg_id == target_pdg; }
    );
}

int find_prefsr(
    int idx,
    int n_gen,
    const int* gen_pdg_id,
    const int* gen_mother_idx
) {
    const int pdg_id = gen_pdg_id[idx];
    for (int depth = 0; depth < 30; ++depth) {
        const int mother = gen_mother_idx[idx];
        if (mother < 0 || mother >= n_gen || mother == idx) break;
        if (gen_pdg_id[mother] != pdg_id) break;
        idx = mother;
    }
    return idx;
}

bool photon_has_quarkonium_between_parent(
    int photon_idx,
    int parent_idx,
    int n_gen,
    const int* gen_pdg_id,
    const int* gen_mother_idx,
    const std::vector<int>& quarkonium_pdgs
) {
    int idx = gen_mother_idx[photon_idx];
    for (int depth = 0; depth < 30; ++depth) {
        if (idx < 0 || idx >= n_gen || idx == parent_idx) return false;
        if (is_quarkonium(gen_pdg_id[idx], quarkonium_pdgs)) return true;

        const int next_idx = gen_mother_idx[idx];
        if (next_idx == idx) return false;
        idx = next_idx;
    }
    return false;
}

int select_signal_particles(
    int n_gen,
    const double* gen_pt,
    const double* gen_eta,
    const double* gen_phi,
    const double* gen_mass,
    const int* gen_pdg_id,
    const int* gen_status,
    const int* gen_mother_idx,
    int parent_pdg,
    const std::vector<int>& quarkonium_pdgs,
    const std::vector<double>& quarkonium_masses,
    SelectedParticles& selected
) {
    std::vector<int> photon_candidates;
    std::vector<std::pair<int, int>> mu_plus_candidates;
    std::vector<std::pair<int, int>> mu_minus_candidates;

    for (int idx = 0; idx < n_gen; ++idx) {
        const int pdg_id = gen_pdg_id[idx];
        const int status = gen_status[idx];

        if (pdg_id == 22 && (status == 1 || status == 23)) {
            const int parent_idx = find_ancestor(idx, parent_pdg, n_gen, gen_pdg_id, gen_mother_idx);
            if (parent_idx >= 0 && !photon_has_quarkonium_between_parent(
                    idx, parent_idx, n_gen, gen_pdg_id, gen_mother_idx, quarkonium_pdgs)) {
                photon_candidates.push_back(idx);
            }
        }

        if (pdg_id == -13 && status == 1) {
            const int quarkonium_idx = find_ancestor_if(
                idx,
                n_gen,
                gen_pdg_id,
                gen_mother_idx,
                [&quarkonium_pdgs](int ancestor_pdg) {
                    return is_quarkonium(ancestor_pdg, quarkonium_pdgs);
                }
            );
            if (quarkonium_idx >= 0) mu_plus_candidates.push_back({idx, quarkonium_idx});
        }

        if (pdg_id == 13 && status == 1) {
            const int quarkonium_idx = find_ancestor_if(
                idx,
                n_gen,
                gen_pdg_id,
                gen_mother_idx,
                [&quarkonium_pdgs](int ancestor_pdg) {
                    return is_quarkonium(ancestor_pdg, quarkonium_pdgs);
                }
            );
            if (quarkonium_idx >= 0) mu_minus_candidates.push_back({idx, quarkonium_idx});
        }
    }

    if (photon_candidates.empty()) return 2;
    if (mu_plus_candidates.empty()) return 3;
    if (mu_minus_candidates.empty()) return 4;

    int best_photon = -1;
    int best_photon_distance = 999;
    double best_photon_pt = -1.0;

    for (int photon_idx : photon_candidates) {
        int distance = 0;
        int idx = photon_idx;
        for (int depth = 0; depth < 30; ++depth) {
            const int mother = gen_mother_idx[idx];
            if (mother < 0 || mother >= n_gen || mother == idx) break;
            ++distance;
            if (gen_pdg_id[mother] == parent_pdg) break;
            idx = mother;
        }

        if (distance < best_photon_distance ||
            (distance == best_photon_distance && gen_pt[photon_idx] > best_photon_pt)) {
            best_photon_distance = distance;
            best_photon_pt = gen_pt[photon_idx];
            best_photon = photon_idx;
        }
    }

    int best_mu_plus = -1;
    int best_mu_minus = -1;
    double best_mass_distance = std::numeric_limits<double>::infinity();

    for (const auto& mu_plus_candidate : mu_plus_candidates) {
        for (const auto& mu_minus_candidate : mu_minus_candidates) {
            const int mu_plus_idx = mu_plus_candidate.first;
            const int mu_plus_quarkonium_idx = mu_plus_candidate.second;
            const int mu_minus_idx = mu_minus_candidate.first;
            const int mu_minus_quarkonium_idx = mu_minus_candidate.second;

            if (mu_plus_quarkonium_idx != mu_minus_quarkonium_idx) continue;

            const double mu_plus_mass = particle_mass(gen_pdg_id[mu_plus_idx], gen_mass[mu_plus_idx]);
            const double mu_minus_mass = particle_mass(gen_pdg_id[mu_minus_idx], gen_mass[mu_minus_idx]);
            const TLorentzVector mu_plus = pt_eta_phi_m_to_4vec(
                gen_pt[mu_plus_idx], gen_eta[mu_plus_idx], gen_phi[mu_plus_idx], mu_plus_mass);
            const TLorentzVector mu_minus = pt_eta_phi_m_to_4vec(
                gen_pt[mu_minus_idx], gen_eta[mu_minus_idx], gen_phi[mu_minus_idx], mu_minus_mass);
            const double dimuon_mass = (mu_plus + mu_minus).M();

            double nearest_mass_distance = std::numeric_limits<double>::infinity();
            for (double quarkonium_mass : quarkonium_masses) {
                nearest_mass_distance = std::min(nearest_mass_distance, std::abs(dimuon_mass - quarkonium_mass));
            }

            if (nearest_mass_distance < best_mass_distance) {
                best_mass_distance = nearest_mass_distance;
                best_mu_plus = mu_plus_idx;
                best_mu_minus = mu_minus_idx;
            }
        }
    }

    if (best_mu_plus < 0 || best_mu_minus < 0 || best_photon < 0) return 5;

    const int pref_fsr_mu_plus = find_prefsr(best_mu_plus, n_gen, gen_pdg_id, gen_mother_idx);
    const int pref_fsr_mu_minus = find_prefsr(best_mu_minus, n_gen, gen_pdg_id, gen_mother_idx);

    selected.mu_plus_prefsr = pt_eta_phi_m_to_4vec(
        gen_pt[pref_fsr_mu_plus],
        gen_eta[pref_fsr_mu_plus],
        gen_phi[pref_fsr_mu_plus],
        particle_mass(gen_pdg_id[pref_fsr_mu_plus], gen_mass[pref_fsr_mu_plus]));
    selected.mu_minus_prefsr = pt_eta_phi_m_to_4vec(
        gen_pt[pref_fsr_mu_minus],
        gen_eta[pref_fsr_mu_minus],
        gen_phi[pref_fsr_mu_minus],
        particle_mass(gen_pdg_id[pref_fsr_mu_minus], gen_mass[pref_fsr_mu_minus]));
    selected.photon = pt_eta_phi_m_to_4vec(
        gen_pt[best_photon],
        gen_eta[best_photon],
        gen_phi[best_photon],
        particle_mass(gen_pdg_id[best_photon], gen_mass[best_photon]));

    return 0;
}

}  // namespace

extern "C" double lookup_polarisation_scale_factor(
    double cos_theta_star,
    double cos_theta1,
    int parent_pdg
) {
    if (!std::isfinite(cos_theta_star) || !std::isfinite(cos_theta1)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return get_scale_factor(cos_theta_star, cos_theta1, parent_pdg);
}

extern "C" const char* genpart_polarisation_sf_error_message(int code) {
    switch (code) {
        case 0: return "success";
        case 1: return "invalid input: null pointer, output pointer, empty event, or missing quarkonium configuration";
        case 2: return "selection failed: no hard photon from the requested parent";
        case 3: return "selection failed: no status-1 mu+ from the requested quarkonium";
        case 4: return "selection failed: no status-1 mu- from the requested quarkonium";
        case 5: return "selection failed: no mu+ mu- pair sharing the same quarkonium ancestor";
        case 101: return "angle computation failed: null output pointer";
        case 102: return "angle computation failed: invalid quarkonium or parent rest frame";
        case 103: return "angle computation failed: beam direction undefined after boost";
        case 104: return "angle computation failed: invalid beam_choice";
        case 105: return "angle computation failed: zero quarkonium momentum in parent rest frame";
        case 106: return "angle computation failed: zero mu+ momentum in quarkonium rest frame";
        case 107: return "angle computation failed: undefined helicity axis";
        case 108: return "angle computation failed: zero photon momentum in parent rest frame";
        case 109: return "angle computation failed: beam-photon plane normal undefined";
        case 110: return "angle computation failed: mu+mu- plane normal undefined";
        default: return "unknown error";
    }
}

extern "C" int compute_genpart_polarisation_sf(
    int n_gen,
    const double* gen_pt,
    const double* gen_eta,
    const double* gen_phi,
    const double* gen_mass,
    const int* gen_pdg_id,
    const int* gen_status,
    const int* gen_mother_idx,
    int parent_pdg,
    int n_quarkonium,
    const int* quarkonium_pdgs,
    const double* quarkonium_masses,
    int beam_choice,
    int signed_phi,
    double* out_cos_theta_star,
    double* out_cos_theta1,
    double* out_phi1,
    double* out_scale_factor
) {
    set_nan(out_cos_theta_star, out_cos_theta1, out_phi1, out_scale_factor);

    if (n_gen <= 0 || n_quarkonium <= 0 ||
        !gen_pt || !gen_eta || !gen_phi || !gen_mass ||
        !gen_pdg_id || !gen_status || !gen_mother_idx ||
        !quarkonium_pdgs || !quarkonium_masses ||
        !out_cos_theta_star || !out_cos_theta1 || !out_phi1 || !out_scale_factor) {
        return 1;
    }

    const std::vector<int> quarkonium_pdg_vec(quarkonium_pdgs, quarkonium_pdgs + n_quarkonium);
    const std::vector<double> quarkonium_mass_vec(quarkonium_masses, quarkonium_masses + n_quarkonium);

    SelectedParticles selected;
    const int selection_status = select_signal_particles(
        n_gen,
        gen_pt,
        gen_eta,
        gen_phi,
        gen_mass,
        gen_pdg_id,
        gen_status,
        gen_mother_idx,
        parent_pdg,
        quarkonium_pdg_vec,
        quarkonium_mass_vec,
        selected
    );
    if (selection_status != 0) {
        *out_scale_factor = 1.0;
        return selection_status;
    }

    double cos_theta_star = std::numeric_limits<double>::quiet_NaN();
    double cos_theta1 = std::numeric_limits<double>::quiet_NaN();
    double phi1 = std::numeric_limits<double>::quiet_NaN();

    const int angle_status = compute_angles_root(
        selected.mu_plus_prefsr.Px(), selected.mu_plus_prefsr.Py(), selected.mu_plus_prefsr.Pz(), selected.mu_plus_prefsr.E(),
        selected.mu_minus_prefsr.Px(), selected.mu_minus_prefsr.Py(), selected.mu_minus_prefsr.Pz(), selected.mu_minus_prefsr.E(),
        selected.photon.Px(), selected.photon.Py(), selected.photon.Pz(), selected.photon.E(),
        beam_choice,
        signed_phi,
        &cos_theta_star,
        &cos_theta1,
        &phi1
    );
    if (angle_status != 0) return 100 + angle_status;

    *out_cos_theta_star = cos_theta_star;
    *out_cos_theta1 = cos_theta1;
    *out_phi1 = phi1;
    *out_scale_factor = lookup_polarisation_scale_factor(cos_theta_star, cos_theta1, parent_pdg);
    return 0;
}
