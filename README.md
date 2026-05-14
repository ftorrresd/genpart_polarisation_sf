# GenPart Polarisation Scale Factors

Python wrapper plus C++ backend to compute the angular variables from NanoAOD `GenPart_*` arrays and return the polarisation scale factors from `scale_factors.h`.

## Build

Requirements:

- ROOT with `root-config` in `PATH`
- `g++` with C++17 support
- Python with NumPy
- `uproot` for `example_nanoaod.py`

Compile:

```bash
cd genpart_polarisation_sf
make clean
make
```

Run the example:

```bash
python test_example.py
```

Run on one local Z signal file and one local H signal file from `../data/`:

```bash
python example_nanoaod.py --events 5
```

## Python Usage

```python
import numpy as np
from genpart_polarisation_sf import compute_event

result = compute_event(
    GenPart_pt,
    GenPart_eta,
    GenPart_phi,
    GenPart_mass,
    GenPart_pdgId,
    GenPart_status,
    GenPart_genPartIdxMother,
    parent_pdg=23,
    quarkonium="upsilon",
)

print(result.cos_theta_star, result.cos_theta1, result.phi1, result.scale_factor)
```

For multiple events, pass a list or jagged collection of per-event arrays:

```python
from genpart_polarisation_sf import GENPART_BRANCHES, compute_many

out = compute_many(
    GenPart_pt_events,
    GenPart_eta_events,
    GenPart_phi_events,
    GenPart_mass_events,
    GenPart_pdgId_events,
    GenPart_status_events,
    GenPart_genPartIdxMother_events,
    parent_pdg=23,
    quarkonium="upsilon",
)

scale_factors = out["scale_factor"]
status = out["status"]
```

You can also pass a mapping with the NanoAOD branch names, which is the most convenient form with `uproot`:

```python
branches = events.arrays(GENPART_BRANCHES)

out = compute_many(
    branches,
    parent_pdg=23,
    quarkonium="upsilon",
)
```

If `GenPart_mass` is not available, use `GENPART_MINIMAL_BRANCHES` or omit that argument. The wrapper fills zero masses and the C++ backend assigns the physical muon mass for `pdgId == +/-13` when needed.

```python
from genpart_polarisation_sf import GENPART_MINIMAL_BRANCHES, compute_many

branches = events.arrays(GENPART_MINIMAL_BRANCHES)
out = compute_many(branches, parent_pdg=23, quarkonium="upsilon")
```

## Options

`parent_pdg`:

- `23`: Z scale-factor table
- `25`: H scale-factor table

`quarkonium`:

- `"upsilon"`: accepts `553`, `100553`, `200553`
- `"jpsi"`: accepts `443`
- `(pdg_ids, masses)`: custom tuple of arrays

`beam_choice`:

- `"+z"` or `0`
- `"-z"` or `1`
- `"candidate_rapidity"` or `2`, default
- `"collins_soper"` or `3`

The default is `"candidate_rapidity"` because this matches `plot_angles.C` (`BEAM_CHOICE = 2`) and therefore matches the convention used to produce `scale_factors.h`. It chooses the `+z` beam for parent `pz >= 0` and the `-z` beam otherwise.

The event selection mirrors `plot_angles.C`: it selects a hard photon from the requested parent, status-1 muons from a common quarkonium ancestor, uses pre-FSR muons for the angle computation, and then evaluates `SF(cos_theta_star) * SF(cos_theta1)`.

If the GenPart scan does not find the required hard photon, `mu+`, or `mu-`, the event is treated as neutral: `scale_factor` is `1.0`, the angles are `NaN`, and `status` records the selection failure code.

