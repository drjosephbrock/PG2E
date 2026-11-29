# pg2equil

Converts a US3D **perfect-gas air** solution (`data-1sp.h5`) into an
**11-species, two-temperature** US3D solution (`data_equil.h5`). Each cell is
put in local chemical equilibrium, computed with
[Mutation++](https://github.com/mutationpp/Mutationpp).

The main use is restarting a nonequilibrium (11-species) run from a converged
perfect-gas solution. That gives a much better starting point than a uniform
freestream.

## What it does

For every interior cell and every boundary face:

1. It reads `rho`, `u`, `v`, `w` and `T` from the perfect-gas file.
2. It finds the equilibrium state that matches the cell (see [Matching modes](#matching-modes)).
3. It writes the species densities `rhos[11]`, `u`, `v`, `w`, `T`, `Tv = T` and `res`.

Everything else is copied unchanged: grid zones, `bcmap`, `bcnames`, run
attributes, input text and any extra groups. The `/info/solver` metadata is
patched to match a native US3D 11-species file:

| Item | Value |
|------|-------|
| `svnames` (17) | `rhosN2 rhosO2 rhosNO rhosNO+ rhosN2+ rhosO2+ rhosN rhosO rhosN+ rhosO+ rhose u v w T Tv res` |
| `bvnames` (33) | `svnames` + `flx-rhos*` (11) + `flx-ru flx-rv flx-rw flx-re flx-rev` |
| attributes | `ns=11 nsv=17 nbv=33 neq=16 nveq=1 ichem=1 ivib=2 idmod=1`, `gas`, `species` |

The species order matches `air-11sp.dat`.

## Requirements

- A C++17 compiler and CMake 3.16 or newer
- **Mutation++**, built in Release mode (`NDEBUG`) and installed
- **HDF5** C library (1.10, 1.12 or 1.14). A parallel (MPI) HDF5 build also
  works; CMake then finds and links MPI automatically.
- Linux or macOS. On Linux, the default worker count follows the CPU affinity
  mask, so it respects Slurm and cgroup limits. On macOS it is the number of
  online CPUs.

## Build

Point CMake at the install prefixes of Mutation++ and HDF5:

```sh
cmake -B build -DCMAKE_PREFIX_PATH="$HOME/opt/install/mutaiton++;$HOME/opt/install/hdf5"
cmake --build build
```

Setting `-Dmutation++_DIR=<prefix>/lib/cmake/mutation++` and
`-DHDF5_DIR=<prefix>/cmake` also works.

CMake looks for the Mutation++ data tree (`mechanisms/ mixtures/ thermo/ ...`)
and builds its path into the binary, so runs don't need those folders in the
working directory. It checks these places in order:

1. `-DMPP_DATA_DIR=<path>`
2. `$MPP_DATA_DIRECTORY`
3. `$MPP_DIRECTORY/data`
4. `<prefix>/data` next to the Mutation++ install, then `<src>/data` when the install is `<src>/install`

If none is found, CMake prints a warning. In that case, give the path at run
time with `--mpp-data` or `MPP_DATA_DIRECTORY`.

Building by hand also works:

```sh
g++ -O2 -std=c++17 src/pg2equil.cpp -o pg2equil \
    -I$MPP_DIRECTORY/install/include/mutation++ -I<eigen3 include> \
    -L$MPP_DIRECTORY/install/lib -lmutation++ -lhdf5
```

## Usage

```sh
pg2equil [data-1sp.h5] [data_equil.h5] [options]
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--mode rhoe\|rhot` | `rhoe` | Energy matching mode (see below) |
| `--mixture NAME` | `air_11` | Mutation++ mixture. It must contain the 11 US3D species. |
| `--yn2 Y` | `0.767` | N2 mass fraction of the perfect-gas air (O2 = 1 − Y). **Set it to match your 11-species inflow BC.** |
| `--gamma G` | `1.4` | Perfect-gas ratio of specific heats |
| `--mw MW` | from `--yn2` | Perfect-gas molar mass, in kg/kmol |
| `--tref T` | `298.15` | Reference temperature for energy matching, in K |
| `--tfrozen T` | `500` | Cells with `T_pg` below this keep the frozen N2/O2 composition |
| `--gas FILE` | `air-11sp.dat` | US3D gas file name written to `/info/solver` |
| `--mpp-data DIR` | — | Mutation++ data directory. This overrides the env var and the built-in path. |
| `-j N` | all CPUs | Number of worker processes. The default respects the CPU affinity mask, so it follows the Slurm allocation. |

Example for a Slurm job:

```sh
srun -n 1 -c 32 ./build/pg2equil data-1sp.h5 data_equil.h5 --yn2 0.767
```

The output file is **overwritten** if it already exists.

## Matching modes

### `rhoe` (default): conserve density and internal energy

First, the perfect-gas energy is moved onto the Mutation++ reference, where
h = 0 for N2 and O2 at 298.15 K:

```
e = e_mpp,frozen(Tref) + cv_pg · (T_pg − Tref),     cv_pg = R / (γ − 1)
```

Then the code solves for the T at which the equilibrium energy at `(rho, T)`
equals `e`. The solver is a safeguarded secant/Newton iteration on the bracket
`[150 K, T_pg]`. If `--gamma` or `--mw` give a perfect-gas cv above that of
frozen air, the root can lie above T_pg, and the upper bound is widened
automatically. The iteration also has a bisection fallback and a hard iteration cap. Each step
solves an inner `(rho, T) → P` fixed point. The code does not use Mutation++'s
own `(rho, e)` equilibrium solve because its iteration has no cap and can hang.

Density, momentum and total energy are all conserved, so this is the right mode
for restarts. The equilibrium T comes out **lower** than `T_pg` in hot regions,
because energy goes into dissociation.

### `rhot`: keep density and temperature

This mode solves for the pressure whose equilibrium composition reproduces
`rho` at `T_pg`. Energy is **not** conserved.

### Cold cells

Cells with `T_pg < --tfrozen` keep the frozen N2/O2 composition. At those
temperatures equilibrium is frozen air to round-off anyway, and skipping the
Gibbs solver avoids trouble at cryogenic freestream temperatures. In `rhoe`
mode, T is still adjusted so that the energy matches.

### Boundary fluxes

US3D recomputes boundary fluxes on restart, so they are only diagnostic. They
are mapped as follows:

```
flx-rhos_k = Y_k · flx-rho
flx-ru/rv/rw   copied
flx-re        += flx-rho · (h_new − h_pg)
flx-rev        = flx-rho · e_v
```

## Parallelism

All cells and faces are independent. Rows are handed out in chunks of 256 to
**forked worker processes** through a shared atomic counter. Threads are not an
option because Mutation++'s equilibrium solver keeps its work matrices in
function-local `static` variables, so two threads in one process would corrupt
each other's solves.

The parent reads the input once, and the children share it copy-on-write.
Results go into a shared anonymous `mmap`. While the workers run, the parent
prints progress and an ETA every 5 s.

## Failure behaviour

- If any state fails to converge, the program reports the failure count and the
  first failing row, and exits with status 1. That run's `interior` and
  `boundaries` are not written.
- If a worker crashes, the program exits with status 1.
- On any failure, the incomplete output file is deleted.
- Rows with `rho ≤ 0` or `T ≤ 0` are written as all zeros, and the program
  prints a warning with how many rows that affected.

## Input checks

- The input must have exactly one `rhos*` column, no `Tv` column, and at least
  one `/solution/run_N` group that contains an `interior` dataset.
- `bvnames` must start with the same columns as `svnames`, in the same order.
- Columns are found by name. `res` and the flux columns are optional and are
  written as 0 if missing.
- The input and output must be different files. Different spellings of the same
  path, symlinks and hard links are all caught.
- Options are range-checked: `--gamma > 1`, `--mw > 0`, `--tref > 0`,
  `--tfrozen ≥ 0`.
