# The G4CMP reference solver: what it is, and how to rebuild it

G4CMP is the reference phonon and quasiparticle solver for this chain. This
file describes the patch that makes the trap sweeps possible and how to build
it.

## Upstream

| | |
|---|---|
| G4CMP | `g4cmp-V10-05-00`, installed to `$HOME/opt/g4cmp-1141` |
| Geant4 | **11.4.1 only** |
| example | `examples/quasiparticle`, from `$HOME/opt/src/G4CMP-1141` |

**Geant4 11.4.2 segfaults before tracking a particle.**
`G4CMPConfigManager::setPhysicsModelID()` guards on
`#elif G4VERSION_NUMBER < 1142`, so 11.4.2 is the first release to take the
`#else` branch and it does not work: `G4Exception TRACK0982, Process/model ID
<-1> is invalid`, core dump at the first track. The example's own README
specifies 11.4.1. G4CMP's top-level README (Geant4 10 through 10.7) predates
its `ChangeHistory`, which shows development against Geant4 11; check
`ChangeHistory` when choosing a version.

## l3trap.patch

The example's geometry is compile-time. `l3trap.patch` makes the parts RAD
needs to sweep readable from the environment at RUN time, which is what turned
a recompile-per-configuration study into a sweepable grid (the shipped record
holds 450 trap configurations).

Two files, four hunks:

- `include/QuasiparticleDetectorParameters.hh`: the parameter block becomes
  `const` values computed by getenv-backed inline accessors.
- `src/QuasiparticleDetectorConstruction.cc`: back-side trap islands and the
  copper housing are built according to those values.

| variable | effect |
|---|---|
| `RAD_CHIP_MM` | die lateral size |
| `RAD_THICK_MM` | substrate thickness |
| `RAD_PLAIN` | plain film instead of the resonator pattern |
| `RAD_TRAP_PITCH_MM` | island spacing (0 = stock geometry, bit-for-bit) |
| `RAD_TRAP_FRAC` | fraction of the back face covered |
| `RAD_TRAP_ABS` | phonon absorption probability per encounter |
| `RAD_TRAP_THICK_UM` | island thickness |
| `RAD_NO_HOUSING` | omit the copper housing |

**What depends on this patch.** The placement arms, the whole trap grid and the no-trap thickness series (`RAD_THICK_MM`; all five thicknesses were run on the patched binary) in `src/radchain/data/l3_kernel/runs.jsonl`,
which the `g4cmp-kernel` phonon backend draws from.

### Apply and build

```bash
# VERIFIED clean-room rebuild, 2026-09-29. Every line matters; see below.
D=$HOME/rad/l3trap
cp -r $HOME/opt/src/G4CMP-1141/examples/quasiparticle "$D"
cd "$D"
patch -p1 --dry-run < <repo>/g4cmp/l3trap.patch   # check first
patch -p1          < <repo>/g4cmp/l3trap.patch

export G4CMPINSTALL=$HOME/opt/g4cmp-1141/share/G4CMP   # NOT the install prefix
source $HOME/opt/geant4-11.4.1/bin/geant4.sh           # required for Geant4_DIR

mkdir -p build && cd build && cmake .. && make -j8
```

**The two things that make this fail, both found by doing it:**

1. **`G4CMPINSTALL` is the `share/G4CMP` subdirectory, not the install
   prefix.** The example's `CMakeLists.txt` does
   `include($ENV{G4CMPINSTALL}/FindGeant4.cmake)` on line 14 and
   `set(CMAKE_PREFIX_PATH $ENV{G4CMPINSTALL}/../..)` on line 7, so it has to be
   the directory holding `FindGeant4.cmake` with the install prefix two levels
   up. Pointing it at `$HOME/opt/g4cmp-1141` fails at line 14. Earlier notes
   said "set `G4CMPINSTALL` to the 1141 install", which is two levels off.
2. **`geant4.sh` must be sourced.** `CMAKE_PREFIX_PATH` from step 1 points into
   the G4CMP prefix, which contains no Geant4, so `find_package(Geant4)` fails
   with "Add the installation prefix of Geant4 to CMAKE_PREFIX_PATH". Sourcing
   it is what supplies `Geant4_DIR`, and `Geant4_USE_FILE` on line 23 is empty
   without it. Passing `-DG4CMP_DIR` and `-DGeant4_DIR` on the command line is
   NOT sufficient on its own, because line 14 still reads the env var.

`G4CMPINSTALL` is load-bearing. A build against `$HOME/opt/g4cmp` links a
`libG4cmp.so` that crashes at event start, and if both prefixes exist it is
easy to get wrong. `l3_kernel_job.sh` now refuses
rather than running such a binary.

### Verify the build is the one you think it is

```bash
strings build/libg4cmpQuasiparticle.so | grep -c RAD_TRAP_PITCH_MM   # want >= 1
ldd  build/g4cmpQuasiparticle | grep libG4cmp                        # want -1141
RAD_TRAP_PITCH_MM=0 ./build/g4cmpQuasiparticle <macro>               # bit-for-bit stock
```

The stock example's `libg4cmpQuasiparticle.so` has **zero** occurrences of
`RAD_TRAP_PITCH_MM`. That is the check `l3_kernel_job.sh` runs, because a
binary without the knobs does not complain: it returns stock geometry, so a
sweep over pitch produces identical kernels and reads like a physics result.

## cutrap.patch: an energy-dependent Cu trap inside G4CMP

`cutrap.patch` goes on top of `l3trap.patch`. Under `RAD_TRAP_MODEL` it
replaces the trap islands' fixed absorption with a Cu cascade computed at each
phonon's energy; without it the build behaves as `l3trap.patch`. It is what
produced the `c_*` kernels in `src/radchain/data/l3_kernel/runs_cu.jsonl.gz`
(9,216 runs, 900 configurations).

```bash
patch -p1 < <repo>/g4cmp/l3trap.patch
patch -p1 < <repo>/g4cmp/cutrap.patch     # then build as above
```

| variable | effect |
|---|---|
| `RAD_TRAP_MODEL` | unset or `fixed`: the `RAD_TRAP_ABS` behaviour of `l3trap.patch`. `tracked`, `kaplanqp` or `yelton`: the Cu cascade model (`radchain.cu_trap` documents all three) |
| `RAD_TRAP_THICK_UM` | Cu thickness; must be 1 or 10 under a copper model (the binary refuses anything else) |
| `RAD_CU_FACE` | `flat` (default): one flat, bonded Si/Cu face for both directions. `open`: the 1.2.0 to 1.3.0 behaviour, 0.736 in and every phonon out |
| `RAD_CU_FACE_TABLE` | absolute path to `g4cmp/cu_face.csv`, the chance of leaving the Cu by angle and type; needed for `flat`. `l3_kernel_job.sh` sets it |

Under a copper model a phonon reaching an island enters the Cu with
probability 0.795 and otherwise keeps the surface's own scattering. Inside, the
cascade runs in `include/rad_cucascade.hh`, which matches `cu_trap`. A phonon that
reaches the face from inside leaves with the chance in the table (0.164 on
average for phonons spread as in equilibrium; `kaplanqp` uses its own steeper
angles and gets out 0.25 to 0.49 of the time at 0.5 to 36.9 meV) and otherwise stays in the Cu. Both numbers come from one flat face with
the constants of La Magna and Catelani (arXiv:2607.13870, Table 1). The table was computed with Cogitan's own flat-face solver
(not in this release), which gives that paper's Cu/Si averages to three decimals. Returned phonons at or above
the cut are re-emitted into the substrate, and lower-energy returns are
dropped. The cut is 0.3503131 meV, just below 2 Delta(Teff) of the example's Al
film (Delta0 176 ueV). `radchain.phonon` uses 180 ueV, Yelton's Al gap, as its
film gap, which is why `cu_trap`'s default cut differs. Each run also writes
`traptally.txt` with per-call counts. `RAD_CT2_NULL` and `RAD_CT2_KILLQP` are
test-only switches from the checks this build passed.

`l3_kernel_job.sh` runs the build with `RAD_EXE` pointing at it. It refuses a
copper model when the binary lacks `cutrap.patch` (a plain `l3trap.patch` build
would ignore `RAD_TRAP_MODEL` and run fixed absorption), and it refuses the
test-only switches.

**Checks this build passed with the flat face (Cogitan, 2027-01-01).** With
`RAD_CU_FACE=open`, 18 runs across all six (model, thickness) cells reproduced the
old pair breaks and trap tally exactly. The C++ and Python cascades agreed in 30 of 30
(model, thickness, energy) cells, the largest difference 0.0016; that tests the coding,
not the physics. Over the 9,216 runs 0.7945 to 0.7956 of island hits entered the Cu in
each cell, against 0.795 set; the energy kept per call inside the full simulation
matched each model run alone within 0.002; and energy closed in every call. Four runs
aborted in teardown (rc 134) after complete output; each repeated byte for byte twice
more and was kept (these four records have `wall_s` 0). One segfaulted (rc 139) after complete output and was kept.

**Checks the 1.2.0 to 1.3.0 build passed (`RAD_CU_FACE=open` today; Cogitan CT2
stage, 2026-12-15).** The trap is consulted on
0.735 to 0.736 of island hits, the set rate. All six (model, thickness) cells
sit slightly below 0.736, about 0.1% low in total, and the cause is not
established. Per-call absorption inside the full simulation matched each model
run alone in 30 of 30 (model, thickness, energy) cells, within 0.008. Four
fixed-mode test runs reproduced their shipped records in every field except
wall time.

Teardown can abort (glibc heap message, rc 134) or segfault (rc 139) after all
output is written. This happened in 2 of 11,520 runs: one heap abort (a copper
run), which repeated with identical output in 3 of 3 attempts, and one segfault
(a fixed-mode run), accepted after complete output. The heap abort failed the
stage's exit rule as first written; the rule was amended to accept it before
any result was computed. A rerun does not help a heap abort.
`l3_kernel_job.sh` stops on a non-zero exit before scoring and leaves the step
file in the job folder: score it with `python -m radchain.score_kernel` (same
arguments as the script) before any rerun, because a rerun deletes the job
folder.

## Guards in `l3_kernel_job.sh`

| exit | condition |
|---|---|
| 2 | not exactly seven arguments, or a tag that is empty or not letters, digits, `.`, `_`, `-` (checked before any folder is deleted) |
| 2 | `RAD_CT2_NULL` or `RAD_CT2_KILLQP` is set (test-only switches) |
| 3 | a `RAD_*` geometry variable is set but the detector library has no knobs, or `RAD_TRAP_MODEL` names a copper model but the library lacks `cutrap.patch` or was built from the 1.2.0 to 1.3.0 version of it |
| 4 | `libG4cmp.so` resolves outside the `-1141` install |
| 5 | no G4CMP macro at `RAD_BASE_MAC` (default: `g4cmp/base.mac`), or no table at `RAD_CU_FACE_TABLE` under the flat face |

The tag and the scored JSON do not record the face. Keep `open` and `flat` runs in
separate folders; `radchain.phonon` reads every `c_*` tag as the same kind of run.

The ldd check runs **after** the script exports `LD_LIBRARY_PATH`, so it tests
what will actually be loaded rather than what the binary was linked against.
An env override that fixes a bad link is fine; a bad link with no override is
not.

`RAD_EXE` overrides the binary, defaulting to
`$HOME/rad/l3trap/build/g4cmpQuasiparticle`.

## Other traps, recorded so they are not rediscovered

- **`G4LATTICEDATA` must be exported by hand** or the binary aborts with
  `Unable to open Si/config.txt`. `g4cmp_env.sh` is not reliable here, and this
  was hit on both 09-15 and 09-19.
- **`pkill -f <path>` kills its own shell** when the pattern appears in the
  shell's own command line. It killed two running jobs.
- **`ulimit -v` is not a usable guard for Geant4.** It reserves a large virtual
  address space with a small resident set, and a 3 GB cap killed every job at
  event start. Control memory with parallelism; `RAD_JOB_KB` exists for the
  no-housing case where phonons live long enough that 22 concurrent jobs
  OOM-killed a sweep. Keep parallelism low enough for your RAM.
- **Cost depends enormously on whether the geometry has a phonon sink**: 0.66 s
  per primary with back-side traps, 58.88 s with housing and no traps (both in
  the shipped record). With no sink at all, an earlier test that is not in the
  record ran past 1200 s per primary. Quote the configuration with any cost or speedup figure.
