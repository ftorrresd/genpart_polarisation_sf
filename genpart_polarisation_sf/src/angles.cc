#include <cmath>
#include <limits>

#include "TLorentzVector.h"
#include "TVector3.h"

namespace {

constexpr double EPS = 1e-12;

double clamp(double x, double lo = -1.0, double hi = 1.0) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

TLorentzVector boosted_to_rest(const TLorentzVector& v, const TLorentzVector& ref) {
    TLorentzVector out(v);
    out.Boost(-ref.BoostVector());
    return out;
}

bool unit3(const TVector3& v, TVector3& out) {
    const double mag = v.Mag();
    if (mag < EPS || !std::isfinite(mag)) {
        return false;
    }
    out = v;
    out *= (1.0 / mag);
    return true;
}

void set_nan(double* a, double* b, double* c) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (a) *a = nan;
    if (b) *b = nan;
    if (c) *c = nan;
}

} // namespace


extern "C" int compute_angles_root(
    // mu+
    double mup_px, double mup_py, double mup_pz, double mup_E,

    // mu-
    double mum_px, double mum_py, double mum_pz, double mum_E,

    // photon
    double pho_px, double pho_py, double pho_pz, double pho_E,

    // beam convention:
    //   0 = +z beam
    //   1 = -z beam
    //   2 = choose beam according to sign of X pz
    //   3 = Collins-Soper-like axis
    int beam_choice,

    // 1 -> signed phi in [-pi, pi]
    // 0 -> unsigned phi in [0, pi]
    int signed_phi,

    // outputs
    double* out_cos_theta_star,
    double* out_cos_theta1,
    double* out_phi1
) {
    if (!out_cos_theta_star || !out_cos_theta1 || !out_phi1) {
        return 1; // null output pointer
    }

    set_nan(out_cos_theta_star, out_cos_theta1, out_phi1);

    TLorentzVector mu_plus(mup_px, mup_py, mup_pz, mup_E);
    TLorentzVector mu_minus(mum_px, mum_py, mum_pz, mum_E);
    TLorentzVector photon(pho_px, pho_py, pho_pz, pho_E);

    TLorentzVector psi = mu_plus + mu_minus;
    TLorentzVector X = psi + photon;

    if (psi.M() < EPS || X.M() < EPS) {
        return 2; // invalid rest frame
    }

    // ------------------------------------------------------------
    // Boost objects to X rest frame
    // ------------------------------------------------------------
    TLorentzVector mu_plus_X  = boosted_to_rest(mu_plus, X);
    TLorentzVector mu_minus_X = boosted_to_rest(mu_minus, X);
    TLorentzVector photon_X   = boosted_to_rest(photon, X);
    TLorentzVector psi_X      = boosted_to_rest(psi, X);

    // ------------------------------------------------------------
    // Beam direction in X rest frame
    // ------------------------------------------------------------
    const double Ebeam = 1.0;

    TLorentzVector beam_plus(0.0, 0.0, +Ebeam, Ebeam);
    TLorentzVector beam_minus(0.0, 0.0, -Ebeam, Ebeam);

    TLorentzVector beam_plus_X  = boosted_to_rest(beam_plus, X);
    TLorentzVector beam_minus_X = boosted_to_rest(beam_minus, X);

    TVector3 zhat;

    if (beam_choice == 0) {
        if (!unit3(beam_plus_X.Vect(), zhat)) return 3;
    } else if (beam_choice == 1) {
        if (!unit3(beam_minus_X.Vect(), zhat)) return 3;
    } else if (beam_choice == 2) {
        if (X.Pz() >= 0.0) {
            if (!unit3(beam_plus_X.Vect(), zhat)) return 3;
        } else {
            if (!unit3(beam_minus_X.Vect(), zhat)) return 3;
        }
    } else if (beam_choice == 3) {
        TVector3 b1, b2;
        if (!unit3(beam_plus_X.Vect(), b1)) return 3;
        if (!unit3(beam_minus_X.Vect(), b2)) return 3;

        TVector3 cs_axis = b1 - b2;
        if (!unit3(cs_axis, zhat)) return 3;
    } else {
        return 4; // invalid beam_choice
    }

    // ------------------------------------------------------------
    // cos(theta*)
    // angle between Psi direction and beam direction in X rest frame
    // ------------------------------------------------------------
    TVector3 psi_hat_X;
    if (!unit3(psi_X.Vect(), psi_hat_X)) return 5;

    double cos_theta_star = clamp(psi_hat_X.Dot(zhat));

    // ------------------------------------------------------------
    // cos(theta1)
    // helicity angle of mu+ in the Psi rest frame
    // ------------------------------------------------------------
    TLorentzVector mu_plus_psi = boosted_to_rest(mu_plus, psi);
    TLorentzVector X_psi       = boosted_to_rest(X, psi);

    TVector3 mu_plus_hat_psi;
    if (!unit3(mu_plus_psi.Vect(), mu_plus_hat_psi)) return 6;

    TVector3 helicity_axis = X_psi.Vect();
    helicity_axis *= -1.0;

    if (!unit3(helicity_axis, helicity_axis)) return 7;

    double cos_theta1 = clamp(mu_plus_hat_psi.Dot(helicity_axis));

    // ------------------------------------------------------------
    // phi1
    // angle between:
    //   normal to beam-gamma plane
    //   normal to dimuon plane
    // both in X rest frame
    // ------------------------------------------------------------
    TVector3 gamma_hat_X;
    if (!unit3(photon_X.Vect(), gamma_hat_X)) return 8;

    TVector3 n_prod = zhat.Cross(gamma_hat_X);
    if (!unit3(n_prod, n_prod)) return 9;

    TVector3 n_mumu = mu_plus_X.Vect().Cross(mu_minus_X.Vect());
    if (!unit3(n_mumu, n_mumu)) return 10;

    double cos_phi = clamp(n_prod.Dot(n_mumu));

    double phi1 = 0.0;

    if (signed_phi) {
        double sin_phi = gamma_hat_X.Dot(n_prod.Cross(n_mumu));
        phi1 = std::atan2(sin_phi, cos_phi);
    } else {
        phi1 = std::acos(cos_phi);
    }

    *out_cos_theta_star = cos_theta_star;
    *out_cos_theta1 = cos_theta1;
    *out_phi1 = phi1;

    return 0; // success
}
