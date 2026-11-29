// =============================================================================
//  pg2equil.cpp
//
//  Convert a US3D perfect-gas air solution file (data-1sp.h5) into an
//  11-species, two-temperature US3D solution file (data_equil.h5) whose
//  composition is in local chemical equilibrium, computed with Mutation++.
//
//  The output layout matches a native US3D 11-species file:
//    /info/solver   svnames(17) = rhos[11], u, v, w, T, Tv, res
//                   bvnames(33) = svnames + flx-rhos[11], flx-ru/rv/rw, flx-re, flx-rev
//                   ns, nsv, nbv, neq, nveq, ichem, ivib, idmod, gas, species patched
//    /solution/run_N/interior    (nc+ng, 17)
//    /solution/run_N/boundaries  (nf, 33)
//  Everything else (grid zones, bcmap, bcnames, run attributes, input text,
//  any extra groups/datasets) is copied unchanged.
//
//  Thermodynamic matching (per cell and per boundary face):
//    --mode rhoe (default)  Conserve density and specific internal energy.
//        The perfect-gas energy is put on the Mutation++ reference
//        (h = 0 for N2, O2 at 298.15 K):
//            e = e_mpp,frozen(Tref) + cv_pg * (T_pg - Tref),  cv_pg = R/(gamma-1)
//        then T is found such that the equilibrium energy at (rho, T) equals
//        e (bounded safeguarded secant solve; compositions from Mutation++).
//        Momentum and total energy are conserved, so this is the right choice
//        for restarting a nonequilibrium run from a converged perfect-gas one.
//    --mode rhot            Keep density and temperature; find the pressure
//        whose equilibrium composition reproduces rho at T.
//    Cells with T_pg < --tfrozen (default 500 K) keep the frozen N2/O2
//    composition (equilibrium there is frozen air to round-off anyway, and it
//    avoids the Gibbs solver at cryogenic freestream temperatures).
//    Tv = T everywhere (thermal equilibrium).
//
//  Boundary fluxes are diagnostic in US3D (recomputed on restart). They are
//  mapped as: flx-rhos_k = Y_k * flx-rho, momentum fluxes copied,
//  flx-re += flx-rho * (h_new - h_pg), flx-rev = flx-rho * ev.
//
//  Build: see CMakeLists.txt, or
//    g++ -O2 -std=c++17 pg2equil.cpp -o pg2equil \
//        -I$MPP_DIRECTORY/install/include/mutation++ -I<eigen3 include> \
//        -L$MPP_DIRECTORY/install/lib -lmutation++ -lhdf5
//  Mutation++ must be built in Release (NDEBUG).
//
//  Mutation++ data (mechanisms/ mixtures/ thermo/ transfer/ transport/) is
//  located from, in order of precedence:
//    1. --mpp-data DIR on the command line
//    2. the MPP_DATA_DIRECTORY environment variable
//    3. MPP_DATA_DIR baked in at compile time (cmake -DMPP_DATA_DIR=...)
//  so the folders never need to be copied next to the run.
//
//  Usage:
//    pg2equil [data-1sp.h5] [data_equil.h5] [options]
//      --mode rhoe|rhot     energy matching (default rhoe)
//      --mixture NAME       Mutation++ mixture (default air_11)
//      --yn2 Y              N2 mass fraction of the perfect-gas air (default 0.767;
//                           O2 = 1 - Y). Match your 11-sp inflow BC.
//      --gamma G            perfect-gas gamma (default 1.4)
//      --mw MW              perfect-gas molar mass, kg/kmol (default from --yn2)
//      --tref T             energy matching reference temperature (default 298.15)
//      --tfrozen T          below this T_pg keep frozen air (default 500)
//      --gas FILE           US3D gas file name written to /info/solver (default air-11sp.dat)
//      --mpp-data DIR       Mutation++ data directory (see above)
//      -j N                 worker processes (default: all CPUs in this
//                           process's affinity mask, e.g. the Slurm allocation)
//
//  Parallelism: every cell/face is independent, so rows are distributed over
//  forked worker processes (not threads: Mutation++'s equilibrium solver uses
//  static work arrays and is not thread safe). See convertRun().
// =============================================================================

#include <cassert>  // some Mutation++ headers use assert without including it
#include "mutation++.h"
#include "GlobalOptions.h"
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <set>
#include <sys/stat.h>
#include <stdexcept>
#include <string>
#include <vector>

#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

using Mutation::Mixture;
using Mutation::MixtureOptions;

// US3D 11-species air ordering (matches air-11sp.dat)
static const std::vector<std::string> US3D_SPECIES = {
    "N2", "O2", "NO", "NO+", "N2+", "O2+", "N", "O", "N+", "O+", "e"};

// ============================================================================
//  HDF5 helpers (C API, works with HDF5 1.10 / 1.12 / 1.14)
// ============================================================================
#define H5CHK(x)                                                              \
    do {                                                                      \
        if ((x) < 0)                                                          \
            throw std::runtime_error(std::string("HDF5 call failed: ") + #x); \
    } while (0)

struct H5Handle {  // RAII wrapper
    hid_t id;
    herr_t (*closer)(hid_t);
    H5Handle(hid_t i, herr_t (*c)(hid_t)) : id(i), closer(c) {
        if (id < 0) throw std::runtime_error("HDF5 open/create failed");
    }
    ~H5Handle() { if (id >= 0) closer(id); }
    H5Handle(const H5Handle&) = delete;
    H5Handle& operator=(const H5Handle&) = delete;
    operator hid_t() const { return id; }
};

static std::string rtrim(const std::string& s) {
    size_t e = s.find_last_not_of(std::string(" \0", 2));
    return (e == std::string::npos) ? std::string() : s.substr(0, e + 1);
}

// Fixed-length, space-padded ASCII string type (US3D convention)
static hid_t makeStrType(size_t n) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, std::max<size_t>(n, 1));
    H5Tset_strpad(t, H5T_STR_SPACEPAD);
    H5Tset_cset(t, H5T_CSET_ASCII);
    return t;
}

static std::vector<std::string> readStringDataset(hid_t loc, const char* name) {
    H5Handle d(H5Dopen2(loc, name, H5P_DEFAULT), H5Dclose);
    H5Handle ft(H5Dget_type(d), H5Tclose);
    H5Handle sp(H5Dget_space(d), H5Sclose);
    hssize_t n = H5Sget_simple_extent_npoints(sp);
    std::vector<std::string> out;
    if (H5Tis_variable_str(ft) > 0) {
        std::vector<char*> buf(n);
        H5Handle mt(H5Tcopy(H5T_C_S1), H5Tclose);
        H5Tset_size(mt, H5T_VARIABLE);
        H5CHK(H5Dread(d, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()));
        for (auto p : buf) { out.push_back(rtrim(p ? p : "")); free(p); }
    } else {
        size_t sz = H5Tget_size(ft);
        H5Handle mt(makeStrType(sz), H5Tclose);
        std::vector<char> buf(n * sz);
        H5CHK(H5Dread(d, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()));
        for (hssize_t i = 0; i < n; ++i)
            out.push_back(rtrim(std::string(&buf[i * sz], sz)));
    }
    return out;
}

static void writeStringDataset(hid_t loc, const char* name,
                               const std::vector<std::string>& s, size_t sz = 20) {
    for (auto& x : s) sz = std::max(sz, x.size());
    std::vector<char> buf(s.size() * sz, ' ');
    for (size_t i = 0; i < s.size(); ++i)
        std::memcpy(&buf[i * sz], s[i].data(), s[i].size());
    hsize_t dims[1] = {s.size()};
    H5Handle t(makeStrType(sz), H5Tclose);
    H5Handle sp(H5Screate_simple(1, dims, NULL), H5Sclose);
    H5Handle d(H5Dcreate2(loc, name, t, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
    H5CHK(H5Dwrite(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()));
}

static void read2D(hid_t loc, const char* name, hsize_t& nr, hsize_t& nc,
                   std::vector<double>& data) {
    H5Handle d(H5Dopen2(loc, name, H5P_DEFAULT), H5Dclose);
    H5Handle sp(H5Dget_space(d), H5Sclose);
    if (H5Sget_simple_extent_ndims(sp) != 2)
        throw std::runtime_error(std::string(name) + " is not 2-D");
    hsize_t dims[2];
    H5Sget_simple_extent_dims(sp, dims, NULL);
    nr = dims[0]; nc = dims[1];
    data.resize(nr * nc);
    H5CHK(H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()));
}

// ---- attributes -------------------------------------------------------------
static herr_t copyAttrCB(hid_t src, const char* name, const H5A_info_t*, void* op) {
    hid_t dst = *static_cast<hid_t*>(op);
    H5Handle a(H5Aopen(src, name, H5P_DEFAULT), H5Aclose);
    H5Handle t(H5Aget_type(a), H5Tclose);
    H5Handle sp(H5Aget_space(a), H5Sclose);
    size_t n = std::max<hssize_t>(H5Sget_simple_extent_npoints(sp), 1);
    std::vector<char> buf(n * H5Tget_size(t));
    H5CHK(H5Aread(a, t, buf.data()));
    H5Handle b(H5Acreate2(dst, name, t, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    H5CHK(H5Awrite(b, t, buf.data()));
    // (variable-length string attributes leak a few bytes here; US3D uses fixed)
    return 0;
}

static void copyAttrs(hid_t src, hid_t dst) {
    hsize_t idx = 0;
    H5CHK(H5Aiterate2(src, H5_INDEX_NAME, H5_ITER_INC, &idx, copyAttrCB, &dst));
}

static void setAttrString(hid_t loc, const char* name, const std::string& v) {
    if (H5Aexists(loc, name) > 0) H5CHK(H5Adelete(loc, name));
    hsize_t dims[1] = {1};
    H5Handle t(makeStrType(v.size()), H5Tclose);
    H5Handle sp(H5Screate_simple(1, dims, NULL), H5Sclose);
    H5Handle a(H5Acreate2(loc, name, t, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    H5CHK(H5Awrite(a, t, v.data()));
}

static void setAttrInt(hid_t loc, const char* name, int v) {
    if (H5Aexists(loc, name) > 0) H5CHK(H5Adelete(loc, name));
    hsize_t dims[1] = {1};
    H5Handle sp(H5Screate_simple(1, dims, NULL), H5Sclose);
    H5Handle a(H5Acreate2(loc, name, H5T_STD_I32LE, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    H5CHK(H5Awrite(a, H5T_NATIVE_INT, &v));
}

// ---- links ------------------------------------------------------------------
static std::vector<std::string> childNames(hid_t grp) {
    H5G_info_t info;
    H5CHK(H5Gget_info(grp, &info));
    std::vector<std::string> names;
    for (hsize_t i = 0; i < info.nlinks; ++i) {
        ssize_t len = H5Lget_name_by_idx(grp, ".", H5_INDEX_NAME, H5_ITER_INC, i,
                                         NULL, 0, H5P_DEFAULT);
        std::string s(len, '\0');
        H5Lget_name_by_idx(grp, ".", H5_INDEX_NAME, H5_ITER_INC, i, &s[0],
                           len + 1, H5P_DEFAULT);
        names.push_back(s);
    }
    return names;
}

static bool isGroup(hid_t loc, const std::string& name) {
    H5O_type_t ty;
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t oi;
    H5CHK(H5Oget_info_by_name3(loc, name.c_str(), &oi, H5O_INFO_BASIC, H5P_DEFAULT));
    ty = oi.type;
#else
    H5O_info_t oi;
    H5CHK(H5Oget_info_by_name(loc, name.c_str(), &oi, H5P_DEFAULT));
    ty = oi.type;
#endif
    return ty == H5O_TYPE_GROUP;
}

// copy every child of src into dst except names in skip
static void copyChildren(hid_t src, hid_t dst, const std::set<std::string>& skip) {
    for (auto& n : childNames(src))
        if (!skip.count(n))
            H5CHK(H5Ocopy(src, n.c_str(), dst, n.c_str(), H5P_DEFAULT, H5P_DEFAULT));
}

static int findCol(const std::vector<std::string>& names, const std::string& n) {
    for (size_t i = 0; i < names.size(); ++i)
        if (names[i] == n) return (int)i;
    return -1;
}

static int needCol(const std::vector<std::string>& names, const std::string& n,
                   const char* where) {
    int i = findCol(names, n);
    if (i < 0) throw std::runtime_error("column '" + n + "' not found in " + where);
    return i;
}

// ============================================================================
//  Equilibrium converter (one per thread: Mutation++ mixtures are not
//  thread safe)
// ============================================================================
struct Settings {
    std::string in = "data-1sp.h5", out = "data_equil.h5";
    std::string mixture = "air_11", gas = "air-11sp.dat";
    std::string mppData;  // from --mpp-data
    int workers = 0;      // 0 = all CPUs this process may use
    bool rhoe_mode = true;
    double yN2 = 0.767, gamma = 1.4, mw = -1.0, Tref = 298.15, Tfrozen = 500.0;
};

static const int NS11 = 11;
struct EqResult {
    std::array<double, NS11> rhos{};  // US3D order (fixed size: no per-cell malloc)
    double T = 0, ev = 0, h = 0;  // K, J/kg (vib-el energy), J/kg (enthalpy, mpp ref)
};

class Converter {
public:
    explicit Converter(const Settings& s) : S(s) {
        MixtureOptions oe(S.mixture);
        oe.setStateModel("Equil");
        eq.reset(new Mixture(oe));
        MixtureOptions on(S.mixture);
        on.setStateModel("ChemNonEqTTv");
        ne.reset(new Mixture(on));

        ns = eq->nSpecies();
        if (ns != (int)US3D_SPECIES.size())
            throw std::runtime_error("mixture " + S.mixture + " does not have 11 species");
        for (auto& us : US3D_SPECIES) {
            int k = eq->speciesIndex(us == "e" ? "e-" : us);
            if (k < 0) throw std::runtime_error("species " + us + " not in mixture");
            map.push_back(k);
        }
        iN2 = eq->speciesIndex("N2");
        iO2 = eq->speciesIndex("O2");

        // Elemental mole fractions of the perfect-gas air
        const double MN2 = eq->speciesMw(iN2), MO2 = eq->speciesMw(iO2);
        const double yO2 = 1.0 - S.yN2;
        std::vector<double> Xe(eq->nElements(), 0.0);
        double nN = 2.0 * S.yN2 / MN2, nO = 2.0 * yO2 / MO2;
        Xe[eq->elementIndex("N")] = nN / (nN + nO);
        Xe[eq->elementIndex("O")] = nO / (nN + nO);
        eq->setDefaultComposition(Xe.data());

        // Perfect-gas constants (Mutation++: Mw in kg/mol, RU in J/mol-K;
        // --mw is given in g/mol = kg/kmol)
        const double mwPG = (S.mw > 0) ? S.mw * 1.0e-3 : 1.0 / (S.yN2 / MN2 + yO2 / MO2);
        Rpg  = Mutation::RU / mwPG;
        cvPG = Rpg / (S.gamma - 1.0);
        // e_eq(T_pg) >= target is guaranteed only if cv_pg <= 5/2 R of the frozen
        // air (translation + rotation, a lower bound on the real cv above Tref).
        // A larger cv_pg (smaller --gamma or --mw) needs the bracket widened.
        const double RairF = Mutation::RU * (S.yN2 / MN2 + yO2 / MO2);
        bracketSafe = cvPG <= 2.5 * RairF * (1.0 + 1.0e-12);

        // Frozen air species densities per unit density
        Yfrozen.assign(ns, 0.0);
        Yfrozen[iN2] = S.yN2;
        Yfrozen[iO2] = yO2;

        // Reference energy of frozen air at Tref (Mutation++ reference)
        eRef = frozenEnergy(1.0, S.Tref);

        // Initialise equilibrium solver warm-start state
        double P0 = 101325.0, T0 = 1000.0;
        eq->setState(&P0, &T0, 1);
        work.assign(2 * ns, 0.0);
        rhosM.assign(ns, 0.0);
        Ybuf.assign(ns, 0.0);
        rsF.assign(ns, 0.0);
    }

    double Rgas() const { return Rpg; }

    // mixture-specific energy on the Mutation++ reference, from perfect-gas T
    double ePerfect(double Tpg) const { return eRef + cvPG * (Tpg - S.Tref); }

    EqResult convert(double rho, double Tpg) {
        EqResult r;
        if (!(rho > 0.0) || !(Tpg > 0.0)) return r;  // leave zeros

        const double eT = ePerfect(Tpg);
        std::vector<double>& Y = Ybuf;
        double T;

        bool frozen = Tpg < S.Tfrozen || (S.rhoe_mode && eT <= 0.0);
        if (frozen) {
            Y = Yfrozen;
            T = S.rhoe_mode ? frozenTemperature(rho, eT, Tpg) : Tpg;
        } else if (S.rhoe_mode) {
            T = equilRhoE(rho, eT, Tpg);
            std::copy(eq->Y(), eq->Y() + ns, Y.begin());
        } else {
            T = Tpg;
            equilRhoT(rho, T, 1.0e-11);
            std::copy(eq->Y(), eq->Y() + ns, Y.begin());
        }

        // Clean round-off and renormalise
        double sum = 0.0;
        for (auto& y : Y) { y = std::max(y, 0.0); sum += y; }
        for (auto& y : Y) y /= sum;

        // Energies at (rhos, T, Tv=T)
        for (int k = 0; k < ns; ++k) rhosM[k] = rho * Y[k];
        double TT[2] = {T, T};
        ne->setState(rhosM.data(), TT, 1);
        ne->getEnergiesMass(work.data());
        r.ev = 0.0;
        for (int k = 0; k < ns; ++k) r.ev += Y[k] * work[ns + k];
        r.h = ne->mixtureHMass();
        r.T = T;
        for (int i = 0; i < ns; ++i) r.rhos[i] = rhosM[map[i]];
        return r;
    }

private:
    double frozenEnergy(double rho, double T) {
        std::vector<double> rs(ns);
        for (int k = 0; k < ns; ++k) rs[k] = rho * Yfrozen[k];
        double TT[2] = {T, T};
        ne->setState(rs.data(), TT, 1);
        return ne->mixtureEnergyMass();
    }

    // Newton on frozen energy: e_frozen(T) = eT
    double frozenTemperature(double rho, double eT, double Tguess) {
        std::vector<double>& rs = rsF;
        for (int k = 0; k < ns; ++k) rs[k] = rho * Yfrozen[k];
        double T = Tguess;
        for (int it = 0; it < 100; ++it) {
            double TT[2] = {T, T};
            ne->setState(rs.data(), TT, 1);
            double f = ne->mixtureEnergyMass() - eT;
            double dT = f / ne->mixtureFrozenCvMass();
            T = std::max(T - dT, 0.5 * T);
            if (std::abs(dT) < 1.0e-10 * T) break;
        }
        return T;
    }

    // (rho, e) equilibrium: find T such that e_eq(rho, T) = eT.
    //
    // We deliberately do NOT use Mutation++'s Equil setState(rho, rho*e, 0):
    // its Newton loop has no iteration cap (it only prints a warning every 50
    // iterations), so a state it can't converge to the 1e-12 tolerance hangs
    // the program. Instead: safeguarded secant/Newton on T inside a bracket,
    // with bisection fallback and a hard iteration limit.
    //
    // Bracket: e_eq(rho,T) is monotone in T. At T = Tlo (150 K) it is below
    // any target we get here (T_pg >= Tfrozen), and at T = T_pg it is above
    // the target (thermally-perfect cv plus dissociation energy both exceed
    // the perfect-gas cv), so the root lies in [Tlo, T_pg].
    double equilRhoE(double rho, double eT, double Tpg) {
        const int    maxIter = 100;
        const double eScale  = std::abs(eT) + 1.0e5;   // J/kg
        const double etol    = 1.0e-9;
        double lo = 150.0, hi = std::max(Tpg, lo + 1.0);
        for (int i = 0; !bracketSafe; ++i) {  // widen hi until e_eq(hi) >= eT
            equilRhoT(rho, hi, 1.0e-6);
            if (eq->mixtureEnergyMass() >= eT) break;
            if (i == 20)
                throw std::runtime_error("(rho,e) equilibrium: no upper bracket below T=" +
                                         std::to_string(hi) + " (check --gamma / --mw)");
            lo = hi;
            hi *= 1.5;
        }

        double T = std::min(std::max(lastTRatio * Tpg, lo), hi);
        double fbest = 1e300, Tbest = T;
        double Tprev = -1.0, fprev = 0.0;      // last tight evaluation (secant)
        double dxOld = hi - lo, dx = dxOld;    // step history (rtsafe-style safeguard)
        // Inexact solve: the inner rho-T loop only needs to be as accurate as
        // the current outer residual; it tightens to 1e-11 near the root.
        double innerTol = 1.0e-6;
        for (int it = 0; it < maxIter; ++it) {
            equilRhoT(rho, T, innerTol);
            const double f = eq->mixtureEnergyMass() - eT;
            const double rel = std::abs(f) / eScale;
            // Inner solve must be ~1e-4 of the outer residual. Only re-evaluate
            // when that is a real (>10x) tightening, so this can't cycle.
            const double need = std::min(1.0e-6, std::max(1.0e-11, 1.0e-4 * rel));
            if (need < 0.1 * innerTol) {
                innerTol = need;
                continue;  // re-evaluate f at the same T with the tighter inner solve
            }
            if (std::abs(f) < std::abs(fbest)) { fbest = f; Tbest = T; }
            if (rel < etol) {
                lastTRatio = T / Tpg;
                return T;
            }
            if (f < 0.0) lo = T; else hi = T;
            if (hi - lo < 1.0e-12 * T) break;

            // Slope de/dT|rho: secant through the last two points once we have
            // them (Mutation++'s equilibrium cv is only a rough estimate of this
            // derivative at low density), equilibrium cv for the first step.
            double dfdT;
            if (Tprev > 0.0 && T != Tprev) dfdT = (f - fprev) / (T - Tprev);
            else                            dfdT = eq->mixtureEquilibriumCvMass();
            Tprev = T; fprev = f;

            // Take the slope step unless it leaves the bracket or isn't
            // converging at least as fast as bisection; otherwise bisect.
            double Tn = (std::isfinite(dfdT) && dfdT > 0.0) ? T - f / dfdT : -1.0;
            dxOld = dx;
            if (!(Tn > lo && Tn < hi) || std::abs(2.0 * (Tn - T)) > std::abs(dxOld)) {
                dx = 0.5 * (hi - lo);
                T = lo + dx;
            } else {
                dx = Tn - T;
                T = Tn;
            }
        }
        // Accept a slightly looser match rather than failing outright
        if (std::abs(fbest) < 1.0e-6 * eScale) {
            equilRhoT(rho, Tbest, 1.0e-11);
            lastTRatio = Tbest / Tpg;
            return Tbest;
        }
        throw std::runtime_error("(rho,e) equilibrium did not converge: rho=" +
                                 std::to_string(rho) + " e=" + std::to_string(eT) +
                                 " T_pg=" + std::to_string(Tpg) + " bracket=[" +
                                 std::to_string(lo) + "," + std::to_string(hi) + "]");
    }

    // Find P such that rho_eq(P, T) = rho, leaving eq set to that state.
    // Fixed-point on P (rho is proportional to P*Mw/T); bounded iterations.
    void equilRhoT(double rho, double T, double tol) {
        double P = rho * Rpg * T * lastPFactor;
        double ratio = 0.0;
        for (int it = 0; it < 100; ++it) {
            eq->setState(&P, &T, 1);
            ratio = rho / eq->density();
            if (!std::isfinite(ratio) || ratio <= 0.0)
                throw std::runtime_error("equilibrium solve returned invalid density at T=" +
                                         std::to_string(T) + " P=" + std::to_string(P));
            if (std::abs(ratio - 1.0) < tol) break;
            P *= ratio;
        }
        if (std::abs(ratio - 1.0) > std::max(1.0e-7, 10.0 * tol))
            throw std::runtime_error("rho-T equilibrium did not converge: rho=" +
                                     std::to_string(rho) + " T=" + std::to_string(T));
        lastPFactor = P / (rho * Rpg * T);
    }

    const Settings& S;
    std::unique_ptr<Mixture> eq, ne;
    int ns = 0, iN2 = -1, iO2 = -1;
    std::vector<int> map;  // US3D index -> Mutation++ index
    std::vector<double> Yfrozen, work, rhosM, Ybuf, rsF;  // per-thread scratch
    double Rpg = 0, cvPG = 0, eRef = 0;
    bool bracketSafe = true;  // see constructor
    double lastTRatio = 0.5, lastPFactor = 1.0;  // warm starts (per thread)
};

// ============================================================================
//  Conversion of one run_N group
// ============================================================================
struct InCols {
    int rho, u, v, w, T, res;          // in svars
    int frho, fru, frv, frw, fre;      // in bvars
};

// ----------------------------------------------------------------------------
//  Parallelism: worker PROCESSES, not threads.
//
//  Mutation++'s equilibrium solver (MultiPhaseEquilSolver.cpp) keeps its Newton
//  and SVD work matrices in function-local `static` variables, so they are
//  shared by every Mixture in a process. Two threads equilibrating at once
//  corrupt each other's solve (and can spin forever). Separate processes each
//  get their own copy, so we fork workers:
//    * input arrays are read once by the parent and shared copy-on-write,
//    * output arrays live in a shared anonymous mmap,
//    * rows are handed out in chunks through a shared atomic counter
//      (dynamic load balancing, since hot-shock cells cost more than freestream).
// ----------------------------------------------------------------------------
static int defaultWorkers() {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {  // respects Slurm/cgroup cpusets
        int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);  // macOS has no affinity masks
    return n > 0 ? (int)n : 1;
}

struct SharedCtl {                 // lives in shared memory
    std::atomic<long> next;        // next row to hand out
    std::atomic<long> done;        // rows finished
    std::atomic<long> nfail;       // rows that threw
    std::atomic<int>  errClaimed;  // first failing row writes errMsg
    std::atomic<long> nzero;       // rows with rho <= 0 or T <= 0 (written as zeros)
    char errMsg[1024];
};

template <class T>
static T* sharedAlloc(size_t n) {
    if (n == 0) n = 1;
    void* p = mmap(NULL, n * sizeof(T), PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        throw std::runtime_error("mmap of " + std::to_string(n * sizeof(T) >> 20) +
                                 " MB shared output failed");
    return static_cast<T*>(p);
}

static void convertRun(hid_t runIn, hid_t runOut, const InCols& c,
                       int nsvIn, int nbvIn, const Settings& S, int nWorkers) {
    const int ns = NS11;
    const int nsv = ns + 6;            // rhos, u, v, w, T, Tv, res
    const int nbv = nsv + ns + 5;      // + flx-rhos, ru, rv, rw, re, rev

    hsize_t nrI, ncI, nrB = 0, ncB = 0;
    std::vector<double> inI, inB;
    read2D(runIn, "interior", nrI, ncI, inI);
    if ((int)ncI != nsvIn)
        throw std::runtime_error("interior has " + std::to_string(ncI) +
                                 " columns, svnames has " + std::to_string(nsvIn));
    bool haveB = H5Lexists(runIn, "boundaries", H5P_DEFAULT) > 0;
    if (haveB) {
        read2D(runIn, "boundaries", nrB, ncB, inB);
        if ((int)ncB != nbvIn)
            throw std::runtime_error("boundaries has " + std::to_string(ncB) +
                                     " columns, bvnames has " + std::to_string(nbvIn));
    }

    // Cells and boundary faces form one independent work list:
    //   k <  nrI : interior row k
    //   k >= nrI : boundary row k - nrI
    const long nI = (long)nrI, nTot = (long)(nrI + nrB);
    const long chunk = 256;
    if (nWorkers > (nTot + chunk - 1) / chunk) nWorkers = (int)std::max<long>(1, (nTot + chunk - 1) / chunk);

    double* outI = sharedAlloc<double>(nrI * nsv);
    double* outB = sharedAlloc<double>(nrB * nbv);
    SharedCtl* ctl = sharedAlloc<SharedCtl>(1);
    new (ctl) SharedCtl();
    ctl->next = 0; ctl->done = 0; ctl->nfail = 0; ctl->nzero = 0; ctl->errClaimed = 0; ctl->errMsg[0] = 0;

    auto work = [&]() {
        Converter conv(S);  // this process's own Mutation++ mixtures
        for (;;) {
            const long k0 = ctl->next.fetch_add(chunk);
            if (k0 >= nTot) break;
            const long k1 = std::min(nTot, k0 + chunk);
            for (long k = k0; k < k1; ++k) {
                const double* row = (k < nI) ? &inI[k * ncI] : &inB[(k - nI) * ncB];
                if (!(row[c.rho] > 0.0) || !(row[c.T] > 0.0)) ctl->nzero.fetch_add(1);
                try {
                    if (k < nI) {
                        const double* a = &inI[k * ncI];
                        double* b = &outI[k * nsv];
                        EqResult r = conv.convert(a[c.rho], a[c.T]);
                        for (int s2 = 0; s2 < ns; ++s2) b[s2] = r.rhos[s2];
                        b[ns + 0] = a[c.u];
                        b[ns + 1] = a[c.v];
                        b[ns + 2] = a[c.w];
                        b[ns + 3] = r.T;
                        b[ns + 4] = r.T;  // Tv = T
                        b[ns + 5] = (c.res >= 0) ? a[c.res] : 0.0;
                    } else {
                        const long i = k - nI;
                        const double* a = &inB[i * ncB];
                        double* b = &outB[i * nbv];
                        const double rho = a[c.rho], Tpg = a[c.T];
                        EqResult r = conv.convert(rho, Tpg);
                        for (int s2 = 0; s2 < ns; ++s2) b[s2] = r.rhos[s2];
                        b[ns + 0] = a[c.u];
                        b[ns + 1] = a[c.v];
                        b[ns + 2] = a[c.w];
                        b[ns + 3] = r.T;
                        b[ns + 4] = r.T;
                        b[ns + 5] = (c.res >= 0) ? a[c.res] : 0.0;

                        const double frho = (c.frho >= 0) ? a[c.frho] : 0.0;
                        double* f = b + nsv;
                        for (int s2 = 0; s2 < ns; ++s2)
                            f[s2] = (rho > 0.0) ? frho * r.rhos[s2] / rho : 0.0;
                        f[ns + 0] = (c.fru >= 0) ? a[c.fru] : 0.0;
                        f[ns + 1] = (c.frv >= 0) ? a[c.frv] : 0.0;
                        f[ns + 2] = (c.frw >= 0) ? a[c.frw] : 0.0;
                        const double hpg = conv.ePerfect(Tpg) + conv.Rgas() * Tpg;
                        f[ns + 3] = ((c.fre >= 0) ? a[c.fre] : 0.0) +
                                    ((rho > 0.0) ? frho * (r.h - hpg) : 0.0);
                        f[ns + 4] = frho * r.ev;
                    }
                } catch (std::exception& e) {
                    ctl->nfail.fetch_add(1);
                    int expected = 0;
                    if (ctl->errClaimed.compare_exchange_strong(expected, 1)) {
                        std::snprintf(ctl->errMsg, sizeof(ctl->errMsg), "%s row %ld: %s",
                                      k < nI ? "interior" : "boundary", k < nI ? k : k - nI, e.what());
                    }
                }
            }
            ctl->done.fetch_add(k1 - k0);
        }
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<pid_t> kids;
    bool crashed = false;
    if (nWorkers <= 1) {
        work();
    } else {
        std::fflush(stdout); std::fflush(stderr);
        for (int w = 0; w < nWorkers; ++w) {
            pid_t pid = fork();
            if (pid < 0) {                 // couldn't fork: parent does the rest
                std::fprintf(stderr, "  warning: fork failed after %d workers\n", w);
                break;
            }
            if (pid == 0) {                // child
                int rc = 0;
                try { work(); } catch (...) { rc = 2; }
                _exit(rc);                 // skip atexit/HDF5 cleanup in the child
            }
            kids.push_back(pid);
        }
        if (kids.empty()) work();

        // Parent: report progress until all workers exit
        size_t alive = kids.size();
        double lastReport = 0.0;
        while (alive > 0) {
            int status;
            pid_t p = waitpid(-1, &status, WNOHANG);
            if (p > 0) {
                --alive;
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                    crashed = true;
                    std::fprintf(stderr, "  worker %d %s %d\n", (int)p,
                                 WIFSIGNALED(status) ? "killed by signal" : "exited with",
                                 WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
                }
                continue;
            }
            usleep(200000);
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el - lastReport >= 5.0) {
                lastReport = el;
                long d = ctl->done.load();
                double rate = d / el;
                std::printf("    %5.1f%%  %ld/%ld rows  %.0f rows/s  ETA %.0f s\n",
                            100.0 * d / nTot, d, nTot, rate, rate > 0 ? (nTot - d) / rate : 0.0);
                std::fflush(stdout);
            }
        }
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (ctl->nzero.load() > 0)
        std::fprintf(stderr, "  warning: %ld row(s) with rho <= 0 or T <= 0 written as zeros\n",
                     ctl->nzero.load());

    std::string err;
    if (crashed || ctl->done.load() != nTot)
        err = "worker process(es) died; " + std::to_string(ctl->done.load()) + "/" +
              std::to_string(nTot) + " rows done";
    else if (ctl->nfail.load() > 0)
        err = std::to_string(ctl->nfail.load()) + " state(s) failed; first: " + ctl->errMsg;

    if (err.empty()) {
        // write2D takes a vector; wrap the shared buffers without an extra copy
        // of the larger array by writing directly
        hsize_t dI[2] = {nrI, (hsize_t)nsv};
        H5Handle spI(H5Screate_simple(2, dI, NULL), H5Sclose);
        H5Handle dsI(H5Dcreate2(runOut, "interior", H5T_IEEE_F64LE, spI, H5P_DEFAULT,
                                H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
        H5CHK(H5Dwrite(dsI, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, outI));
        if (haveB) {
            hsize_t dB[2] = {nrB, (hsize_t)nbv};
            H5Handle spB(H5Screate_simple(2, dB, NULL), H5Sclose);
            H5Handle dsB(H5Dcreate2(runOut, "boundaries", H5T_IEEE_F64LE, spB, H5P_DEFAULT,
                                    H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
            H5CHK(H5Dwrite(dsB, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, outB));
        }
    }
    munmap(outI, std::max<size_t>(1, nrI * nsv) * sizeof(double));
    munmap(outB, std::max<size_t>(1, nrB * nbv) * sizeof(double));
    munmap(ctl, sizeof(SharedCtl));
    if (!err.empty()) throw std::runtime_error(err);

    std::printf("  converted %llu interior + %llu boundary rows in %.1f s (%.0f rows/s, %d workers)\n",
                (unsigned long long)nrI, (unsigned long long)nrB, el,
                el > 0 ? nTot / el : 0.0, std::max<int>(1, (int)kids.size()));
}

// Point Mutation++ at its data tree so it isn't looked for in the cwd.
static void setMppDataDirectory(const Settings& S) {
    std::string dir = S.mppData;
    std::string src = "--mpp-data";
    if (dir.empty()) {
        if (const char* e = std::getenv("MPP_DATA_DIRECTORY")) { dir = e; src = "MPP_DATA_DIRECTORY"; }
    }
#ifdef MPP_DATA_DIR
    if (dir.empty()) { dir = MPP_DATA_DIR; src = "compiled-in MPP_DATA_DIR"; }
#endif
    if (dir.empty())
        throw std::runtime_error(
            "Mutation++ data directory not set: use --mpp-data DIR, set "
            "MPP_DATA_DIRECTORY, or rebuild with -DMPP_DATA_DIR=<mutation++>/data");
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();

    struct stat st;
    std::string probe = dir + "/mixtures";
    if (stat(probe.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
        throw std::runtime_error("Mutation++ data directory '" + dir + "' (from " + src +
                                 ") has no mixtures/ subfolder");

    Mutation::GlobalOptions::dataDirectory(dir);
    Mutation::GlobalOptions::workingDirectory("");  // don't search the cwd first
    std::printf("  Mutation++ data: %s (from %s)\n", dir.c_str(), src.c_str());
}

static Settings parseArgs(int argc, char** argv) {
    Settings S;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--mode") {
            std::string m = next();
            if (m == "rhoe") S.rhoe_mode = true;
            else if (m == "rhot") S.rhoe_mode = false;
            else throw std::runtime_error("--mode must be rhoe or rhot");
        }
        else if (a == "--mixture") S.mixture = next();
        else if (a == "--gas")     S.gas = next();
        else if (a == "--yn2")     S.yN2 = std::stod(next());
        else if (a == "--gamma")   S.gamma = std::stod(next());
        else if (a == "--mw") {
            S.mw = std::stod(next());
            if (S.mw <= 0.0) throw std::runtime_error("--mw must be > 0");
        }
        else if (a == "--tref")    S.Tref = std::stod(next());
        else if (a == "--tfrozen") S.Tfrozen = std::stod(next());
        else if (a == "--mpp-data") S.mppData = next();
        else if (a == "-j" || a == "--procs" || a == "--threads") S.workers = std::stoi(next());
        else if (a == "-h" || a == "--help") {
            std::puts("pg2equil [in.h5] [out.h5] [--mode rhoe|rhot] [--mixture air_11]\n"
                      "         [--yn2 0.767] [--gamma 1.4] [--mw MW] [--tref 298.15]\n"
                      "         [--tfrozen 500] [--gas air-11sp.dat] [--mpp-data DIR] [-j N]");
            std::exit(0);
        }
        else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
        else if (pos == 0) { S.in = a; ++pos; }
        else if (pos == 1) { S.out = a; ++pos; }
        else throw std::runtime_error("too many positional arguments");
    }
    if (S.yN2 <= 0.0 || S.yN2 >= 1.0) throw std::runtime_error("--yn2 must be in (0,1)");
    if (!(S.gamma > 1.0)) throw std::runtime_error("--gamma must be > 1");
    if (!(S.Tref > 0.0)) throw std::runtime_error("--tref must be > 0");
    if (!(S.Tfrozen >= 0.0)) throw std::runtime_error("--tfrozen must be >= 0");
    if (S.in == S.out) throw std::runtime_error("input and output must be different files");
    return S;
}

int main(int argc, char** argv) {
    std::string outCreated;  // removed on failure so no half-written file is left
    try {
        Settings S = parseArgs(argc, argv);
        H5Eset_auto2(H5E_DEFAULT, NULL, NULL);  // we check return codes ourselves

        std::printf("pg2equil: %s -> %s  (mixture %s, mode %s)\n", S.in.c_str(),
                    S.out.c_str(), S.mixture.c_str(), S.rhoe_mode ? "rho-e" : "rho-T");

        setMppDataDirectory(S);

        // Fail early (in the parent) if Mutation++ can't load the mixture
        { Converter probe(S); }
        const int nWorkers = (S.workers > 0) ? S.workers : defaultWorkers();
        std::printf("  worker processes: %d\n", nWorkers);

        H5Handle fin(H5Fopen(S.in.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        struct stat si, so;  // catches ./a.h5 vs a.h5, symlinks, hard links
        if (stat(S.in.c_str(), &si) == 0 && stat(S.out.c_str(), &so) == 0 &&
            si.st_dev == so.st_dev && si.st_ino == so.st_ino)
            throw std::runtime_error("input and output are the same file");
        H5Handle fout(H5Fcreate(S.out.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
        outCreated = S.out;

        // ---- read input variable names ----
        H5Handle solverIn(H5Gopen2(fin, "/info/solver", H5P_DEFAULT), H5Gclose);
        auto sv = readStringDataset(solverIn, "svnames");
        auto bv = readStringDataset(solverIn, "bvnames");
        // boundary rows are indexed with svnames column numbers
        if (bv.size() < sv.size() || !std::equal(sv.begin(), sv.end(), bv.begin()))
            throw std::runtime_error("bvnames does not start with svnames");

        int nrhos = 0;
        for (auto& n : sv) if (n.rfind("rhos", 0) == 0) ++nrhos;
        if (nrhos != 1)
            throw std::runtime_error("input has " + std::to_string(nrhos) +
                                     " species; expected a 1-species perfect-gas file");
        if (findCol(sv, "Tv") >= 0)
            throw std::runtime_error("input already has Tv; expected a perfect-gas file");

        InCols c;
        c.rho = -1;
        for (size_t i = 0; i < sv.size(); ++i) if (sv[i].rfind("rhos", 0) == 0) c.rho = (int)i;
        c.u = needCol(sv, "u", "svnames");
        c.v = needCol(sv, "v", "svnames");
        c.w = needCol(sv, "w", "svnames");
        c.T = needCol(sv, "T", "svnames");
        c.res = findCol(sv, "res");
        c.frho = findCol(bv, "flx-" + sv[c.rho]);
        c.fru = findCol(bv, "flx-ru");
        c.frv = findCol(bv, "flx-rv");
        c.frw = findCol(bv, "flx-rw");
        c.fre = findCol(bv, "flx-re");

        // ---- new variable names ----
        const int ns = (int)US3D_SPECIES.size();
        std::vector<std::string> svOut, bvOut;
        for (auto& s : US3D_SPECIES) svOut.push_back("rhos" + s);
        for (auto s : {"u", "v", "w", "T", "Tv", "res"}) svOut.push_back(s);
        bvOut = svOut;
        for (auto& s : US3D_SPECIES) bvOut.push_back("flx-rhos" + s);
        for (auto s : {"flx-ru", "flx-rv", "flx-rw", "flx-re", "flx-rev"}) bvOut.push_back(s);

        std::string speciesStr;
        for (int k = 0; k < ns; ++k) speciesStr += (k ? "|" : "") + US3D_SPECIES[k];

        // ---- root: attributes + everything except info/solution ----
        H5Handle rootIn(H5Gopen2(fin, "/", H5P_DEFAULT), H5Gclose);
        H5Handle rootOut(H5Gopen2(fout, "/", H5P_DEFAULT), H5Gclose);
        copyAttrs(rootIn, rootOut);
        copyChildren(rootIn, rootOut, {"info", "solution"});

        // ---- /info ----
        H5Handle infoIn(H5Gopen2(fin, "/info", H5P_DEFAULT), H5Gclose);
        H5Handle infoOut(H5Gcreate2(fout, "/info", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
        copyAttrs(infoIn, infoOut);
        copyChildren(infoIn, infoOut, {"solver"});

        // ---- /info/solver ----
        H5Handle solverOut(H5Gcreate2(infoOut, "solver", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
        copyAttrs(solverIn, solverOut);
        copyChildren(solverIn, solverOut, {"svnames", "bvnames"});
        writeStringDataset(solverOut, "svnames", svOut);
        writeStringDataset(solverOut, "bvnames", bvOut);
        setAttrString(solverOut, "gas", S.gas);
        setAttrString(solverOut, "species", speciesStr);
        setAttrInt(solverOut, "ns", ns);
        setAttrInt(solverOut, "nsv", (int)svOut.size());
        setAttrInt(solverOut, "nbv", (int)bvOut.size());
        setAttrInt(solverOut, "neq", ns + 5);
        setAttrInt(solverOut, "nveq", 1);
        setAttrInt(solverOut, "ichem", 1);
        setAttrInt(solverOut, "ivib", 2);
        setAttrInt(solverOut, "idmod", 1);

        // ---- /solution ----
        H5Handle solIn(H5Gopen2(fin, "/solution", H5P_DEFAULT), H5Gclose);
        H5Handle solOut(H5Gcreate2(fout, "/solution", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
        copyAttrs(solIn, solOut);

        int nruns = 0;
        for (auto& name : childNames(solIn)) {
            bool isRun = name.rfind("run_", 0) == 0 && isGroup(solIn, name) &&
                         H5Lexists(solIn, (name + "/interior").c_str(), H5P_DEFAULT) > 0;
            if (!isRun) {
                H5CHK(H5Ocopy(solIn, name.c_str(), solOut, name.c_str(), H5P_DEFAULT, H5P_DEFAULT));
                continue;
            }
            std::printf("  /solution/%s\n", name.c_str());
            H5Handle rIn(H5Gopen2(solIn, name.c_str(), H5P_DEFAULT), H5Gclose);
            H5Handle rOut(H5Gcreate2(solOut, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
            copyAttrs(rIn, rOut);
            copyChildren(rIn, rOut, {"interior", "boundaries"});
            setAttrInt(rOut, "ichem", 1);
            setAttrInt(rOut, "ivib", 2);
            setAttrInt(rOut, "idmod", 1);
            convertRun(rIn, rOut, c, (int)sv.size(), (int)bv.size(), S, nWorkers);
            ++nruns;
        }
        if (nruns == 0) throw std::runtime_error("no /solution/run_N groups found");

        std::printf("done: wrote %s\n", S.out.c_str());
        return 0;
    } catch (std::exception& e) {
        std::fprintf(stderr, "pg2equil error: %s\n", e.what());
        // HDF5 handles are already closed by unwinding when we get here
        if (!outCreated.empty() && std::remove(outCreated.c_str()) == 0)
            std::fprintf(stderr, "  removed incomplete %s\n", outCreated.c_str());
        return 1;
    }
}
