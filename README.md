# radchain: from a particle strike to logical errors in superconducting qubit chips

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24570012.svg)](https://doi.org/10.5281/zenodo.24570012)

`radchain` follows a cosmic ray or gamma ray from the moment it hits a
superconducting quantum chip to the moment an error-corrected qubit is lost. You
describe the chip, and it shows what one hit does at every step:

```
 1  hit            how much energy a particle leaves in the chip       Geant4
        │
 2  spread         where that energy travels and breaks electron       G4CMP
        │          pairs, and how much back-side copper soaks up
 3  qubits         how far each qubit's frequency moves, how fast      published equations
        │          it recovers, and the extra energy loss
 4  logical qubit  the chance that the error-corrected qubit is lost   Stim + PyMatching
        │
 5  several chips  how often one particle takes out two chips of a     erasure analysis
                   code spread over several
```

Use one stage on its own, or stages 1 to 4 in one call. Stage 5 works on the paper's
loss curves, or on ones you make (Several chips, below).

Every stage is physics you can run and change. Nothing in the default chain is
fitted to a target except where it says so, and every place it is says what it
was fitted to.

## What you can ask it

| Question | How |
|---|---|
| Does this chip design lose its logical qubit less often per hit than that one? | `chain.compare(a, b)`, or `radchain --against-weakest ...` |
| What does one hit do to my chip, from start to finish? | `chain.run(design)`, or `radchain ...` |
| How much energy does a muon or a gamma leave in a chip this thick? | `env_grid.spectrum("silicon", "muon", 0.381)` |
| Where does the energy land, and how much does copper on the back soak up? | `phonon.get_backend().film_hits(...)`, `cu_trap` |
| How many qubits does a hit disturb? | `qubit_footprint` |
| If a code is spread over several chips, how often does one particle take out two? | `python -m radchain.analysis.rad_code_block` |
| How often do hits come? | `rate_crosscheck` |

**What it is good for:** comparing designs before anyone builds them: chip
thickness, copper on the back, spacing between chips. Even there, no measurement
has checked which design comes out ahead.

**What it is not good for:** the failure rate of a real chip. The response is
fitted to one device, Google's Willow, and does not carry over to others as it is.
No published measurement checks the loss per hit. Read a difference between two designs, not an
absolute number, and quote the three energy-loss strengths as a range.

## What is in here

| Stage | Code (in `src/radchain/` unless a path is given) | Needs |
|---|---|---|
| Radiation transport: cryostat, die stacks, chip arrays, carriers, muon/gamma/species sources | `src/radchain/geant4/g4_*.py` | `geant4_pybind` |
| Cached deposition spectra (Si, sapphire; several thicknesses) and thickness interpolation | `src/radchain/data/env*`, `env_grid.py` | none |
| Phonon transport: G4CMP build, run-time-configurable trap geometry patch, energy-dependent Cu trap patch, job script, kernel scorer | `g4cmp/`, `score_kernel.py`, `ingest_kernel_runs.py` | Geant4 11.4.1 + G4CMP |
| 3,821 recorded G4CMP runs: 3,681 in the 455 configurations the backend loads (450 trap configurations, thickness × back-side trap pitch × coverage × absorption, plus 5 no-trap thicknesses), and 140 placement and sensitivity runs | `src/radchain/data/l3_kernel/runs.jsonl` | none |
| 9,216 recorded G4CMP runs with an energy-dependent Cu trap: 900 configurations (the 150 trap geometries of the grid above × 3 copper models × 1 and 10 um of Cu) | `src/radchain/data/l3_kernel/runs_cu.jsonl.gz` | none |
| Phonon backend interface + the G4CMP-kernel backend | `src/radchain/phonon.py` | none |
| Back-side Cu trap absorption from Cu island thickness and phonon energy, three cascade models (one follows Yelton et al., PRB 110, 024519 (2024)) | `cu_trap.py` | none |
| Per-qubit absorbed energy on any layout | `qubit_footprint.py` | none |
| Event detection (App. B of arXiv:2506.18228) and the self-consistent response constant | `detection.py` | none |
| Quasiparticle (QP) frequency shift per device (Eq. (G1) of arXiv:2506.18228; Catelani et al., PRB 84, 064517 (2011)) | `qp_shift.py` | none |
| Energy-loss (T1) burst after a hit, fitted to arXiv:2506.18228 (App. D), at three strengths | `energy_loss.py` | none |
| Recovery: recombination (no traps) and trapping regimes | `recovery_google2025.py`, `qp_recovery.py` | none |
| Burst rate cross-checks, second-device test (Li et al., Nat. Commun. 16, 4677 (2025), arXiv:2402.04245) | `rate_crosscheck.py`, `device2_li2025.py` | none |
| One design through every stage, and two designs under the same hits | `chain.py` (the `radchain` command) | `stim`, `pymatching` |
| Logical failure per event: surface-code memory under the burst, decoded | `analysis/rad_pfail_physics.py` | `stim`, `pymatching` |
| Cross-chip erasure, code blocks, erasure policies, bootstrap intervals | `analysis/rad_*.py` | per-event deposit data and `rad_pfail_*` results (below) |
| The sweep launchers that produced the data | `scripts/sweeps/` | WSL/Linux, Geant4 |

## Quick start

```bash
pip install "radchain[analysis]"
```

### From a hit to the logical qubit

Does 10 um of copper over half of the back help, against almost no copper, when a
hit leaves 1 MeV in the chip? About three minutes with four processes:

```bash
radchain --trap-pitch 0.5 --trap-coverage 0.5 --trap-model kaplanqp --cu-um 10 --against-weakest
```

```
A: 0.381 mm chip, traps of absorption 0.2, 5% of the back, 0.5 mm pitch
B: 0.381 mm chip, 10 um copper (kaplanqp), 50% of the back, 0.5 mm pitch
  the same 20 hits on both, anywhere on a 12 mm die: 1000 keV each
  logical qubit of distance 5, 49 qubits, 8.1 mm across

                                                            A                B              B - A
  energy that breaks pairs in the film                    71%              29%
  qubits shifted by over 1 MHz, median                    5.5                1
  loss, frequency shift alone                +0.095 +- 0.024 +0.046 +- 0.024 -0.049 +- 0.034  not resolved
  loss, with energy loss, weak               +0.267 +- 0.061 +0.146 +- 0.038 -0.121 +- 0.030
  loss, with energy loss, short              +0.312 +- 0.065 +0.187 +- 0.045 -0.125 +- 0.029
  loss, with energy loss, long               +0.415 +- 0.080 +0.271 +- 0.064 -0.144 +- 0.029
  Quote the three energy-loss strengths as a range: no measurement checks the loss per hit.
  A value within about 2 standard errors (+-) of 0 is not resolved; more hits or shots narrow it.
  +- leaves out the sampling error of the G4CMP record (typically 0.02 in the share of energy that
  breaks pairs). It is the same for every hit, so more hits do not reduce it.
```

The same from Python:

```python
from radchain import chain

if __name__ == "__main__":                       # needed for workers > 1
    copper = chain.Design(thickness_mm=0.381, trap_pitch_mm=0.5, trap_coverage=0.5,
                          trap_model="kaplanqp", cu_um=10)
    result = chain.compare(chain.weakest_copper(0.381), copper, hit=1000, workers=4)
    print(result)
    result.difference("short")                   # (B - A, standard error)
    result.b.rows                                # every hit, every stage
```

`hit` is the energy left in the chip in keV, or `"muon"`, `"gamma-lines"` or
`"gamma-flat"` to draw from that source's spectrum at the chip's thickness. Those draws
include the many weak hits that do nothing, so they need more hits. No measurement
picks one of the three copper models (`tracked`, `kaplanqp`, `yelton`), and all three assume
a flat copper face: run all three and quote the range.

The chip must be one that was simulated: thickness 0.1, 0.2, 0.381, 0.6 or 1.0 mm; trap
pitch 0.1, 0.25, 0.5, 1, 2 or 4 mm; coverage 0.05, 0.1, 0.25, 0.5 or 0.75; and either a fixed
absorption of 0.2, 0.5 or 1.0, or a copper model with 1 or 10 um. `nearest=True`
(`--nearest`) takes the closest one and says which.

**Do not compare copper with no copper.** The simulations without copper used a
different die (8 mm with its housing, against 4 mm without one), so part of any
difference is the die. At 0.381 mm the two agree on how much energy breaks pairs (73%
against 71 to 75% for the weakest copper, 5% coverage at absorption 0.2, except at 4 mm pitch), but not on
where: 66% of it lands within 1.9 mm of the hit without copper, and 84 to 86% with.
Compare with `chain.weakest_copper(thickness, pitch)` instead. `compare` prints a
note when two designs are not on equal terms. At 4 mm pitch the simulated die holds
a single island, right under the hit, so do not set it against other pitches either.

For long runs, other assumptions or a whole energy range, use the stage itself:

```bash
python -m radchain.analysis.rad_pfail_physics --d 5 --events 50 --shots 500 --workers 4   # a few minutes
```

It prints the chance that a hit destroys the logical qubit, per
deposit range, with standard errors: from the frequency shift alone, and with the
energy loss at three strengths. Quote all three. At d = 5 the base error over the
window is large, so with 500 shots small values are not resolved.

### Several chips

```bash
python -m radchain.analysis.fetch_data           # the paper's data, 281 MB (1.3 GB unpacked)
python -m radchain.analysis.rad_code_block
```

This compares a code spread over five chips that sit 1 mm apart on one carrier (`X1`)
with the same five chips in separate boxes 50 mm apart (`XQ50`). With the paper's loss curves
at conversion 0.5 with an echo, one particle takes out two chips about 50 to 60 times less often in separate boxes.
For your own design, make a loss curve and name it. At distance 7 this takes hours and about
1.5 GB per worker:

```bash
python -m radchain.analysis.rad_pfail_physics --d 7 --tag mine --trap-pitch 0.5 --trap-coverage 0.5 --trap-model kaplanqp --cu-um 10
python -m radchain.analysis.rad_code_block --tags mine
```

Results and data go to `radchain-work/` in the current folder; set `RADCHAIN_WORK`
to keep them elsewhere. In a clone they go to `analysis/`, as before.

### Single stages

To run the tests and the sweeps, work from a clone:

```bash
git clone https://github.com/Cogitan/radchain && cd radchain
pip install -e ".[analysis,test]"
pytest
```

The Willow-class footprint on the G4CMP kernels (about 2 minutes):

```bash
python -m radchain.qubit_footprint
```

In the footprint table, the last column names the fixed band(s) a row fails
("size", "large", "both"), or PASS. The bands are set in `qubit_footprint.py`; the
record of when they were fixed is not part of this release.

Phonon hits for any simulated configuration:

```python
from radchain import phonon
b = phonon.get_backend()                     # "g4cmp-kernel"
hx, hy = b.film_hits(n_phonons=200_000, thickness_mm=0.381)
hx, hy = b.film_hits(n_phonons=200_000, thickness_mm=0.6,
                     trap_pitch_mm=0.5, trap_coverage=0.25, trap_absorption=1.0)
```

How much a back-side Cu island absorbs, from its thickness and the phonon energy,
instead of a hand-set number. Values and Cu-trap kernels from 1.2.0 to 1.3.0 made
the trap too weak: see "Before 1.4.0 the copper traps were too weak" under Known
limits.

```python
from radchain import cu_trap
r = cu_trap.trap_absorption_range(10.0, 10.0)   # 10 meV phonon, 10 um Cu
{m: round(p, 3) for m, p in r.values.items()}
# {'tracked': 0.731, 'kaplanqp': 0.788, 'yelton': 0.795}
cu_trap.kernel_absorptions(r)
# {'inside': [], 'nearest': {'tracked': 0.5, 'kaplanqp': 1.0, 'yelton': 1.0},
#  'above_ceiling': [1.0]}
```

Each value is the share of the phonon's pair-breaking energy the island removes
(`cu_trap.trap_absorption` also gives the returned spectrum). Quote the range, not
one model. `spectrum_absorption` averages over an incident spectrum you supply.
The fixed-absorption kernels were simulated only at 0.2, 0.5 and 1.0 and are
not interpolated, so `kernel_absorptions` says which simulated values the range
covers and leaves the choice to you.

The default cut is 0.36 meV, twice the 180 ueV Al gap that `radchain.phonon`
uses as the film gap. The G4CMP example's own film has Delta0 176 ueV, so the
Cu-trap kernels used a cut just below its 2 Delta, 0.3503131 meV. To compare
`cu_trap` with those kernels, pass `cut_meV=cu_trap.KERNEL_CUT_MEV`. The
tracked model's agreement with G4CMP was measured at a 0.382 meV cut, with
`face="open"` (Known limits).

For Cu islands 1 or 10 um thick, skip the fixed value and use the Cu-trap
kernels, which have the energy dependence and the returned phonons inside G4CMP:

```python
hx, hy = b.film_hits(n_phonons=200_000, thickness_mm=0.381, trap_pitch_mm=0.5,
                     trap_coverage=0.25, trap_model="yelton", cu_um=10)
r = b.film_fraction_range(thickness_mm=0.381, trap_pitch_mm=0.5,
                          trap_coverage=0.25, cu_um=10)
{m: round(f, 3) for m, f in r["values"].items()}
# {'tracked': 0.411, 'kaplanqp': 0.438, 'yelton': 0.434}
```

Each value has a standard error over runs of about 0.02 (8 runs), so the three
models are not distinguishable at this geometry. `r["n_primaries"]` gives the statistics
behind each value, and `r["geometry"]` gives the geometry used, which matters
with `nearest=True`.

The film fraction is the share of the strike's phonon energy that breaks pairs
in the qubit film. At the same geometry the fixed-absorption kernels give 0.645,
0.517 and 0.393 at absorption 0.2, 0.5 and 1.0 (standard error about 0.015).
864 of the 900 Cu-trap configurations pool 40 primaries, as do 432 of the 450
fixed-grid configurations. The 36 at six strong-trap geometries pool 320, eight times the fixed
kernels there.

To simulate a geometry that is not in the record, build G4CMP with the patch
(`g4cmp/README.md`), run `g4cmp/l3_kernel_job.sh` (by default with
`g4cmp/base.mac`, the G4CMP macro the shipped record used; see the script header), and
add the result with `python -m radchain.ingest_kernel_runs --src <dir>`. That
writes into the package's own `data/l3_kernel/runs.jsonl`, so use an editable
install. The backend loads only the `g_*` (trap grid), `kt_*` (no-trap) and
`c_*` (Cu trap, built with `g4cmp/cutrap.patch`) tag families. A run you add
must use the same G4CMP settings as its family (die size, housing, film
pattern; see `scripts/sweeps/run_trap_grid*.sh` and `run_kernel_thickness.sh`),
because those settings are not recorded in a run. The `c_*` runs used the
`run_trap_grid.sh` settings (4 mm, plain film, no housing) plus `RAD_TRAP_MODEL`,
`RAD_TRAP_THICK_UM` and the flat Cu face, launched through a variant of the job
script that is not in this release. The shipped job script refuses a copper model on a
binary built without `cutrap.patch`, or with the 1.2.0 to 1.3.0 version of it.

## Phonon backends

Downstream stages only need, for a strike at the origin, the positions where
pair-breaking energy lands (`phonon.py` documents the contract). The shipped
backend draws them from the recorded G4CMP kernels (binned in radius and
averaged over azimuth), with no interpolation, and it refuses configurations
that were not simulated. In the shipped record G4CMP took 0.4-3 s per primary
phonon with back-side traps and up to about 2 minutes without them. The
record's `pair_breaks` fields count quasiparticle births, two per broken pair;
the backend charges each one the film gap.

Other transport models can be registered with `phonon.register_backend(...)` or
the `radchain.phonon_backends` entry-point group, and every stage then uses them
by name. Cogitan's own transport model plugs in through this same interface;
it is not part of this repository.

## Known limits, stated before you find them

- **Logical failure per hit rests on the energy loss, and no measurement checks
  it.** After a hit, Willow's qubits also lose energy at a raised rate for tens of
  microseconds (arXiv:2506.18228), and in a circuit with an echo that causes most
  of the failures here. Before 1.3.0 it was left out, and the failure per hit was
  far too low. `energy_loss.py` fits its strength to one measured number, a
  median of 9 decayed qubits. The duration is uncertain: the paper describes the
  burst as of order 10 us and also fits 35 +/- 15 us, from its larger bursts only.
  Hence three cases: `short` (10 us), `long` (35 us) and `weak`, which is `short`
  at 0.61 of the strength, a factor from Cogitan's own transport model. None is a
  best estimate, and `long` is not an upper bound. On the 0.381 mm kernel at
  distance 7 with an echo, 11 hits of 1 to 2 MeV destroy the logical qubit 22%
  (`weak`), 27% (`short`) and 38% (`long`) of the time, against about 2% with the
  shift alone.
- **What the energy-loss model assumes.** The decay rate follows the same map as
  the frequency shift. Upward errors, about half as many and over within about
  5 us, are left out. Measure qubits are exposed for the whole round, which is an
  upper estimate: with half of it (`--measure-exposure 0.5`), losses came out
  about 15 to 20% lower at 180 to 400 keV and unchanged within noise at 1 to 2 MeV.
- **The energy-loss strength is uncertain by about -20% to +50%.** As a
  consistency check, we refitted it on the 0.381 mm kernel to all 142 bursts in
  Fig. 9(c) of the same paper instead of their median alone. The fit gave 1.12 per
  us per MHz at 10 us (shipped 1.134; 95% statistical range 1.03 to 1.19) and 0.70
  at 35 us (shipped 0.673; 0.64 to 0.76), so the shipped values stay. This is the
  same chip and run as the first fit, so it is not independent evidence, and at
  35 us the model still makes too few large bursts. The wider range comes from
  changing one assumption at a time. The strength counts decay during readout as
  if it happened in the 1 us wait: if qubits also decay in the first 0.3 us of
  readout (our estimate), the fit falls by about 20%, so the shipped values would
  be too high for a qubit that is only idling. A burst that builds up over 3 us
  raises it by 19 to 46%. If 20% of qubits shift but never decay, it rises by about
  40%. The paper's figure cannot rule out either one. How this range changes the
  failure per hit was not run.
- **Bursts here are narrower than Willow's (below), which lowers the failure per
  hit further.** In an unpublished test with wider bursts (a 0.8 mm kernel, a
  stand-in that no published fact supports) it was about 2 times higher averaged
  over all hits above 180 keV, and 1.3 to 1.5 times at 1 to 2 MeV.
- **The step from frequency shift to error rate is on the strong side.** At the
  default `--conv 0.5` a uniform shift adds about 4% detections at 1 MHz and 10%
  at 2 MHz in the surface code here. The paper measured 2% and 5%, in a repetition
  code. `--conv 0.25` is closer.
- **Before 1.4.0 the copper traps were too weak.** The three Cu models let 73.6%
  of phonons into the copper and every phonon that reached the face from inside
  back out, so the two directions did not balance. They now use one flat,
  perfectly bonded face for both: 79.5% get in and, for phonons spread as in
  equilibrium, 16.4% get out per try, by angle and type. The rest stay in the
  copper and can be absorbed. All 9,216 Cu-trap runs were repeated with the same
  geometries and seeds. Pair breaks in the film, as a ratio to 1.3.0:

  | Model | Cu | median of 150 geometries | six strong-trap geometries, pooled |
  |---|---|---|---|
  | `tracked` | 1 um | 0.81 | 0.67 |
  | `tracked` | 10 um | 0.85 | 0.71 |
  | `kaplanqp` | 1 um | 0.87 | 0.76 |
  | `kaplanqp` | 10 um | 0.98 | 0.94 |
  | `yelton` | 1 um | 0.88 | 0.78 |
  | `yelton` | 10 um | 0.98 | 0.95 |

  The pooled ratios have standard errors of 0.006 to 0.012. So by these models the
  older kernels gave 5 to 50% too many pair breaks pooled over those six, and up to
  about twice as many at single geometries (`tracked`, 1 um). Low coverage is not
  always safe: at 5% coverage the excess was at most about 8% at each island pitch up
  to 2 mm, but 3 to 45% at 4 mm pitch. The six are 0.2, 0.381 and 1.0 mm dies with
  islands at 0.5 mm pitch and 50% coverage or 0.25 mm pitch and 75% coverage.
  Redo any result that used a Cu trap from 1.2.0 to 1.3.0. `cu_trap` still gives
  the old behaviour with `face="open"`; the old kernels are in release 1.3.0. Chips without Cu traps and the fixed-absorption
  kernels are not affected.
- **The flat copper face is an assumption, not a measurement.** Nothing here shows
  that real copper, with its grains and rough faces, behaves this way.
  `kaplanqp` and `yelton` have no positions inside the copper, so how a refused
  phonon carries on is our reading. `kaplanqp` also draws its own, steeper angles
  and gets out 25 to 49% of the time per try (0.5 to 36.9 meV, 1 and 10 um);
  at 16.4% its 1 um trap would be stronger. A change of phonon type at the face is left out.
- **In these models no Cu island absorbs more than 0.795 of a phonon on
  average**, the flat-face chance of getting into the Cu (constants of La Magna
  and Catelani, arXiv:2607.13870, Table 1), so the absorption-1.0 kernels overstate
  a Cu trap modelled this way. `cu_trap` gives absorption from Cu thickness and
  phonon energy in three models. At 1 and 10 um they differ by up to about 1.2x at
  the energies checked (0.4 to 36.9 meV); before 1.4.0 it was up to about 3.5x.
  Thinner Cu spreads more: about 1.6x at 0.3 um and 2.2x at 0.1 um. Close agreement between models does not make them right: they share the
  same face. None is validated against measured data, and no open measurement
  picks one. With `face="open"` the tracked model agreed with G4CMP runs to within
  0.02 at 1 and 10 um, 0.4 to 10 meV. The cascade with the flat face has not been
  compared with G4CMP's own tracked quasiparticles.
- **The Cu-trap kernels (`trap_model`, `cu_um`) exist at 1 and 10 um only**, at
  the 150 trap geometries of the fixed grid, on the same 4 mm plain-film die.
  radchain's implementations of the three models are built into the G4CMP trap
  boundary, and phonons the Cu sends back at or above the film's pair-breaking
  cut are tracked through the chip. Lower-energy returns are dropped, because
  they cannot break pairs in the film (argued from the code, not tested). Only
  Cu is modelled. Births spread across the models by a median 1.08x at 1 um and
  1.06x at 10 um (up to 1.6x). Part of that is sampling noise, since most
  geometries have 8 runs; pooled over the six geometries with 64 runs the spread
  is 1.17x and 1.05x. Use `film_fraction_range` and quote the range.
- **Whether one fixed absorption can stand in for a Cu trap is not tested on the
  current kernels.** On the 1.2.0 to 1.3.0 ones it could not at 1 um under
  `tracked` or `kaplanqp`, even when set to the absorption the Cu trap itself gave
  on that geometry's trap hits: the fixed value gave about 10% fewer births over
  six strong-trap geometries (ratios 0.91 and 0.90, standard error 0.01). `yelton`
  at 1 um (0.92) and `tracked` at 10 um (0.95) were unresolved, and `kaplanqp` and
  `yelton` at 10 um agreed (1.00 and 0.99). For a Cu trap, use the Cu-trap kernels
  instead of a `trap_absorption` value.
- **G4CMP's superconducting rate tables stop at 60 film gaps** (10.56 meV in
  the 176 ueV Al film), and above that G4CMP uses the 60-gap rate. The Cu-trap
  runs inject 36.9 meV phonons. With the 1.2.0 to 1.3.0 Cu traps, rerunning six
  strong-trap geometries with the tables extended to 250 gaps (4,608 runs, same
  seeds) gave 2 to 6% fewer births and left the six comparisons above unchanged. So
  absolute birth counts in the shipped kernels carry an uncertainty of about that
  size from the tables. It was not measured again for the current Cu traps. The extended-table library is not
  part of this release.
- **The trap grid was simulated on a 4 mm die** with a plain film and no
  housing, so those kernels stop near 2 mm from the strike. The no-trap kernels
  use G4CMP's example geometry (8 mm die with its housing). All five were run
  on the patched binary; at 0.381 mm its default settings give the example's
  own thickness.
  Neither is a production qubit die.
- **The no-trap kernels do not reproduce Willow's burst-size distribution**
  (arXiv:2506.18228). `python -m radchain.qubit_footprint` grades four of the
  five thicknesses and shows median sizes of 4 to 20 of 60 qubits across
  thickness and spectrum, against 15 measured, and
  no row passes both fixed bands. The example geometry differs from
  Willow's (no carrier chip, a different housing). The grade is printed rather
  than tuned until it passes.
- **Modelling detection, film and environment does not close that gap.**
  `detection.py` replaces the old 180 keV deposit cut with the paper's App. B
  estimate (Ramsey errors summed over qubits at tau = 750 ns, an event detected
  at about 4 errors, optionally through the Eq. (B1) matched filter), and solves
  the response constant self-consistently with it (`detection.solve_k`, which
  reports a missing or non-unique fixed point instead of picking one). The 180
  keV cut stays available as `rule="deposit-cut"`. In a pre-registered regrade
  (2026-12-04, not part of this release) over die depths of 0.381 to 0.6 mm,
  three gamma spectra and muon shares of 0.10 to 0.70, every configuration that
  gives a prediction has a median burst of 6 to 10 qubits against 15 measured,
  and on the 0.381 mm kernel some have no fixed point. Verdict: FAIL, under
  both the plain and the matched-filter rule. Only effective depths of 0.7 to
  0.8 mm reproduce Fig. 8, and no published fact supplies such a depth.
- **Carrier chip, Al film thickness and the gamma environment are unpublished
  inputs.** Willow's carrier, film thickness and lab gamma background are not
  in the paper. The environment is an input (`qubit_footprint.Environment`:
  `gamma-lines`, `gamma-flat`, `gamma-scatter` or a power law, and the muon
  share among deposits of 180 keV and up). Film thickness enters the response
  through the quasiparticle-density volume (`qp_shift.k_for_device(film_nm=...)`,
  `qp_shift.k_absolute`); with the response constant fitted, it cancels from
  burst size and share and only sets the film x coverage the fit implies. It
  cannot enter the phonon transport without new G4CMP runs: the kernels were
  run at a 90 nm film and the backend refuses any other `film_nm`. No carrier
  kernel ships.
- **The response constant is fitted, and G4CMP is used only for phonons.**
  The chain takes where pair-breaking phonons land from G4CMP and nothing else;
  G4CMP's quasiparticle kinetics are not used, and the frequency response per
  absorbed keV is a fitted constant (below), not a first-principles number.
- **The response coefficient is tied to the transport that fitted it.**
  `qp_shift.K_WILLOW_KHZ_PER_KEV` (44.89 kHz/keV) is fitted to Willow's 2 MHz
  median peak with the shipped backend on the no-trap 0.381 mm kernel, using
  Geant4 gamma-line deposits in a 0.3 mm die (8 seeds of 3000 strikes; see
  `qp_shift.py`). It is the device's response and stays fixed when you change
  the design (traps, thickness). Refit it only when you change the transport
  model: pass `qubit_footprint.fit_k` the per-event absorbed energies from that
  model's no-trap reference, never from a trapped design, or you scale the traps'
  effect back out. `rad_pfail_physics.py --fit-k-reference` also refits it, but
  with its own deposit mix (gamma lines plus 18.4% muons, 0.5 mm die), so it does
  not return 44.89 on the shipped backend.
- **Willow's response does not transfer as-is to other devices.** In Cogitan's
  own tests, made with its own transport model and not part of this release, a
  Willow-calibrated response over-predicted the array-average frequency shifts on
  Pinckney et al.'s JJ-Only array (arXiv:2603.13460) by 30 to 66 times at
  deposits of 57 to 699 keV: about 39 times on a power law fitted across them,
  close to flat in energy, with 216 keV the outlier at 1.5 times off the fit.
  That is an unpublished re-analysis (2026-11-23) using the first Ramsey sample
  after each event in their Figs. 6(e) and 13, with each trace's own pre-event
  baseline. Versions 1 and 2 of the preprint below quote an earlier version of the same fit, in
  which the factor fell from 70 to 80 times at 57 to 216 keV to 22 times at 699
  keV; most of that fall came from mixing later Ramsey samples and inconsistent
  baselines into the targets. The preprint's other figure, 16 times at 699 keV
  against Pinckney et al.'s 100 kHz upper bound, is a separate comparison that
  the re-analysis did not repeat. The cause of the gap is unresolved, and nothing
  here shows the shipped backend transfers either.
- **The second-device check (`device2_li2025.py`) uses only the energy a muon
  leaves in the die.** Quasiparticle tunnelling and junction orientation are not
  modelled, and the energy-loss burst is fitted to Willow only. Li et al. measured
  a muon-coincident
  parity-burst rate of 0.40 per minute per cm^2 and, with separate detectors, a
  muon flux of 0.506; our ratio of the two is 79 +/- 4%. They do not state that
  share, and they note the burst rate may be underestimated because a muon
  affects a limited area of the chip. Every sensitive threshold the chain infers
  sits below every simulated muon deposit, so it predicts 100%, and it prints the
  comparison rather than grading it. Before 1.1.1 the code took the 0.40 burst
  rate as the flux, which made the ratio over 99% by construction.
- The quasiparticle-birth kernel is axisymmetric (azimuth-averaged) and taken at
  one strike depth and primary phonon energy. A few runs (`s3_*`, `s4_*` tags)
  probe sensitivity.
- Births within 30 um of the strike are recorded by the scorer only as a count;
  the backend places them uniformly within 30 um. They are 0.04-3.7% of births
  in the no-trap kernels (the most at 0.1 mm) and up to ~18% in thin trapped
  ones.
- The no-trap kernels include reflection at the simulated 8 mm die's edge, so
  for strikes near the edge of a larger die the outer geometry is approximate.
- **The logical-qubit stage uses a 12 mm die, and a patch above distance 7 does
  not fit on it.** At distance 9, 48 of the 161 qubits lie outside the die and never
  feel a hit; at distance 11, 128 of 241. `chain.run` refuses these and
  `rad_pfail_physics` prints a warning. The paper's distance-11 curves were made
  this way. How much it changes them is not known.
- Some docstrings mention pre-registered tests and earlier file locations from
  the research history. Those records, including the CT2, Y1 and Y1b checks
  behind 1.2.0 and the flat-face checks behind 1.4.0, are not part of this release. The paper below covers the
  published results.

## Data not in git

The per-event Geant4 deposit files used by the erasure and code-block analysis
(about 1.3 GB, `bench/rad_data/` in the data record of the paper below) are not
in git. `python -m radchain.analysis.fetch_data` downloads the record (281 MB), checks it and
unpacks the deposits into `rad_data/` and the paper's loss curves into
`results/paper_v3/`. `--curves-only` fetches just the curves (1.5 MB). Both folders
are in `analysis/` in a clone, in `radchain-work/` in the current folder otherwise, or
wherever `RADCHAIN_WORK` points. The sweep
scripts take `RADCHAIN_REPO` (this repository), `RADCHAIN_DATA` (where to write
deposits) and `RADCHAIN_PY` (a Python with `geant4_pybind`).

`rad_apply_perase` and the scripts built on it (`rad_code_block`,
`rad_erasure_policy`, `rad_policy_threshold`, `rad_block_bootstrap`) also read
loss curves, `results/rad_pfail_<tag>.json`, for tags `d7_conv0.25_echo`,
`d7_conv0.5_echo`, `d7_conv1.0_echo` and `d7_conv0.5_noecho` (plus d5/d11 for
`--distance`). Produce them with `rad_pfail_physics --d 7 --conv ... [--noecho]`
(hours each at the default 150 events x 1000 shots). For a tag you have not
produced, the scripts use the paper's fetched curves, at its three energy-loss
strengths (`low`, `c35`, `high`), and say so. Those were made with Cogitan's own
transport model, which is not in this repository, so they will not match runs
on the shipped backend.

Before 1.5.0 `fetch_data` got the curves of version 1 of the record, which leave out the
energy loss and are far too low. Fetching again, `--curves-only` included, moves those to
`results/paper_v1/`. A curve of your own without the energy loss is still read, with a
warning and the old base-error formula (Status, below).

A result file made with the energy loss holds `p_loss` for every event at
`off` (shift only), `weak`, `short` and `long`, and the scripts above run all
three strengths. A run stops rather than replace a result made with other settings,
another seed or more events; give it its own `--tag`, or pass `--overwrite`.
`rad_pfail_merge.py` refuses parts made with the same seed. `--energy-loss off`
writes the 1.2.0 format, under a name ending in `_shiftonly` unless you give a
`--tag`.

## Papers and data

- D. Henderson, *Correlated radiation erasures limit cross-chip erasure codes in
  modular superconducting processors: a simulation study* (2026).
  doi:10.5281/zenodo.24412996. Versions 1 and 2 leave out the energy-loss burst.
  Version 3 corrects them and withdraws their detection results.
- Data and code: doi:10.5281/zenodo.24412856
- This software (all versions): doi:10.5281/zenodo.24570012

## Status

1.5.0: from the hit to the logical qubit in one call, and every stage in the install. New: `radchain.chain` and the
`radchain` command run one design from the hit to the logical qubit, or two designs
under the same hits. The scripts for the logical qubit and for several chips moved into
the package as `radchain.analysis`, so `pip install` includes them; the old
`python analysis/<name>.py` commands and module imports still work from a clone. `fetch_data` now gets
version 3 of the paper's results, which include the energy loss, and the scripts run its three strengths
together; run it again if you fetched before. New warnings: a patch wider than the die,
and comparing copper with no copper. No change to any number the earlier stages give.
1.4.0: the copper traps now reflect phonons back into the copper (Known limits).
**Cu-trap results from 1.2.0 to 1.3.0 have too many pair breaks** by these models:
5 to 50% pooled over six strong-trap geometries, up to about twice as many at single
ones. The `c_*` record was simulated again (9,216 runs, same geometries and
seeds), so `film_hits(..., trap_model=, cu_um=)` and `film_fraction_range` return new
numbers. `cu_trap` functions take `face`: `"flat"` (new default) or `"open"` (the old
behaviour, same numbers for the same seed). The constant `cu_trap.P_SI_CU` is now
0.795; the old 0.736 is `P_SI_CU_OPEN`. `g4cmp/cutrap.patch` has the same switch as
`RAD_CU_FACE` and needs the table `g4cmp/cu_face.csv`; `l3_kernel_job.sh` refuses a
build made with the older patch. If you added your own `c_*` runs, simulate them again:
a run does not record which face it used. Result files from
`rad_pfail_physics.py --trap-model` now record the face (`cu_face`), and older ones are
neither replaced without `--overwrite` nor merged with new parts. No change to the fixed-absorption or no-trap
kernels, the footprint, detection, energy loss or K.
1.3.0: the energy-loss burst after a hit is part of the failure per event, on by
default, at three strengths to be quoted together (`energy_loss.py`, Known limits).
**Failure per hit from earlier versions is far too low.** `rad_pfail_physics.py` runs both a Z and an
X memory and reports P(Z flip) + P(X flip); its result files hold `p_loss` instead
of `p_fail`, so an older reader stops instead of using the wrong number.
`--energy-loss off` gives the 1.2.0 numbers exactly, in a file named `..._shiftonly`.
The base error is now removed by parity, dividing by 1 - 2 f0 instead of 1 - f0. The
old form, kept in the `off` mode and for reading older files, reads about 18% low at d = 5 and 1 to 3% low at
d = 7. With `--k` or `--fit-k-reference` the strength is refitted at that K, or set
it with `--g`. The erasure, code-block and
policy scripts run all three strengths, and `rad_erasure_policy.py` now counts
chips lost to hits below 180 keV, which it used to assume harmless. Fixed:
`rad_code_block.py` and `rad_erasure_policy.py` stopped on the paper's own data,
which has no gamma run for one layout. No change to the kernels, the footprint,
detection or K.
1.2.0: back-side Cu traps whose absorption depends on Cu thickness and phonon
energy. `cu_trap` computes it in three cascade models. The new `c_*` record holds
9,216 G4CMP runs with those models built into the trap boundary (`g4cmp/cutrap.patch`),
and `film_hits(..., trap_model=, cu_um=)` draws from it. `film_fraction_range`
gives the three-model range for a geometry, and `rad_pfail_physics.py` takes
`--trap-model` and `--cu-um`. Under a copper model `trap_absorption` is refused,
and `nearest=True` never swaps the model, the Cu thickness, or the kind of trap.
The checks behind the new kernels are summarised in `g4cmp/README.md` and the
Known limits above. `KernelConfig` gained two fields with defaults (`trap_model`,
`cu_um`), and `backend.kernels` and `configs()` now include the 900 copper
configurations; filter on `trap_model` to get the 1.1 set. `load_kernels` now
pools a tag once across files and refuses two different records with one tag,
and `G4CMPKernelBackend` takes `cu_path`. `l3_kernel_job.sh` refuses a copper
model on a binary without `cutrap.patch` and the test-only `RAD_CT2_*`
switches. No change to the fixed-absorption or no-trap kernels, the footprint,
detection or K.
1.1.1: the second-device check uses Li et al.'s detector muon flux (0.506 per minute
per cm^2) instead of their muon-burst rate (0.40); the ratio of the two, 79 +/- 4%, is
printed and not graded (Known limits). Everything the check infers moves with it: the
bit-flip threshold from 691 to 744 keV (bit-flip share 4.4% to 3.5%), the gamma-scatter
parity threshold from 55 to 73 keV, the gamma-flat floor from 6.86% to 5.59% (still
unreachable), and gamma-lines, unreachable in 1.1.0, now gives 7 keV. `rate_crosscheck`
uses the gamma-scatter 73 keV for both gamma spectra on device 2 (in 1.1.0 there was no
gamma-lines threshold to use; using the scatter one is now a choice): the Willow gamma
ratio at 0.3 mm goes from 0.29x to 0.32x (gamma-lines) and from 0.24x to 0.30x
(gamma-scatter). No change to the kernels, the footprint, detection or K.
1.1.0: event detection from App. B of arXiv:2506.18228 (`detection.py`) with a
self-consistently solved response constant; the gamma environment and Al film thickness
as inputs; the Willow regrade with these modelled still fails (Known limits). Existing
footprint functions keep the 180 keV cut; the new detection functions default to App. B. 1.0.3: the Pinckney comparison above updated to the 2026-11-23 re-analysis (README
only). 1.0.2: fixes from an independent review, no change to the kernels, the footprint or
K. The P_fail summary prints unclipped means with standard errors; the device-2 check
no longer passes a threshold that cannot fail; the job script refuses missing or unsafe
arguments; `analysis/fetch_data.py`; matplotlib dropped from `[analysis]`. 1.0.1 added
the citation files. The interfaces above (`phonon.get_backend`, `film_hits`,
`register_backend`, the `radchain.phonon_backends` entry point) are kept stable
within 1.x. The limits listed above are open questions, not bugs scheduled for a fix.

## License

- Code: Apache-2.0 (`LICENSE`).
- `g4cmp/l3trap.patch`, `g4cmp/cutrap.patch` and `g4cmp/base.mac` modify files
  from G4CMP's `examples/quasiparticle` and are distributed under GPL-3.0, the
  license of G4CMP (`g4cmp/NOTICE`, full text in `g4cmp/COPYING`). None of them
  is in the Python package. The rest of this repository reads G4CMP's output files and does not
  link against it.
- Data in `src/radchain/data/`: CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/); credit "Cogitan, radchain"
  (`NOTICE`).

G4CMP: M.H. Kelsey et al., NIM A 1055, 168473 (2023).
