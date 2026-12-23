"""Check fpvsim's wave forces against OpenFAST 5's HydroDyn module.

One free float, or two 1.5 m apart, in a regular wave. fpvsim's linear motion is prescribed to HydroDyn,
which reads WAMIT-format coefficients, rebuilds radiation from its own memory-effect convolution
and returns the water loads. If both agree, those loads equal the floats' mass times acceleration
plus their weight.

The memory effect needs damping at all frequencies, so the mesh is much finer than fpvsim needs:
a coarse one has false resonances at high frequency that spoil the comparison.

    python prototypes/openfast_hydrodyn_check.py path/to/hydrodyn_driver 1     (or 2, for two floats)
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from fpvsim.environment import Waves
from fpvsim.hydrodynamics import excitation, radiation
from fpvsim.layout import G, RHO_WATER, Array

DEPTH, PERIOD, HEIGHT = 20.0, 2.5, 0.05
FLOATS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PANELS, HIGHEST = {1: (20, 10.0), 2: (16, 8.5)}[FLOATS]     # rad/s; above this the mesh is too coarse
DT, DURATION = 1 / 32, 60.0     # OpenFAST compares single and double precision times, so DT must be exact in binary

array = Array(FLOATS, 1, 4.0, 4.0, 2.5, 2.5, 0.5, 500, 1, 12, 0)
n = array.count
wave = Waves.regular(HEIGHT, PERIOD, 250, DEPTH)
w = wave.omega[0]
z = array.float_height / 2 - array.draft
area, draft, m = 6.25, array.draft, array.mass

# HydroDyn refers everything to a point at the still water line; fpvsim uses the float centre.
one = np.eye(6)
one[0, 4], one[1, 3] = z, -z                 # centre motion from waterline motion
to_centre = np.kron(np.eye(n), one)

# Linear motion, as in tests/test_hydrodynamics.py
mass = np.kron(np.eye(n), np.diag([m, m, m] + [m * (2.5**2 + 0.5**2) / 12] * 2 + [m * 2 * 2.5**2 / 12]))
tilt = RHO_WATER * G * 2.5**4 / 12 + m * G * (-draft / 2 - z)   # about the float centre
k = np.kron(np.eye(n), np.diag([0, 0, RHO_WATER * G * area, tilt, tilt, 0]))
a, b = radiation(array, w, DEPTH, PANELS)
along = (array.centres().reshape(-1, 2) @ wave.direction).repeat(6)
x = excitation(array, w, DEPTH, wave.direction, PANELS) * np.exp(1j * wave.k[0] * along) * HEIGHT / 2
q = np.linalg.solve(k - w**2 * (mass + a) - 1j * w * b, x)
needed = to_centre.T @ (-w**2 * mass @ q)     # force and moment amplitudes about the waterline point
# Moving the weight from the centre to the waterline point adds its overturning moment.
needed[3::6] -= m * G * z * q[3::6]
needed[4::6] -= m * G * z * q[4::6]
motion = np.linalg.solve(to_centre, q)


def wamit(folder: Path) -> None:
    grid = np.unique(np.concatenate([np.arange(0.25, HIGHEST + 0.01, 0.25), [w]]))
    import capytaine as cpt
    from fpvsim import hydrodynamics as h

    body, names = h._body(array, PANELS)
    rows1 = []
    for omega in (0.0, math.inf, *grid):
        if omega in (0.0, math.inf):
            r = h._solver().solve_all([cpt.RadiationProblem(body=body, radiating_dof=d, omega=omega, rho=RHO_WATER,
                                                            water_depth=math.inf) for d in names],
                                      keep_details=False, progress_bar=False)
            aa = np.array([[i.added_masses[d] for d in names] for i in r])
            bb, period = None, -1 if omega == 0 else 0
        else:
            aa, bb = radiation(array, omega, DEPTH, PANELS)
            bb, period = to_centre.T @ bb @ to_centre / (RHO_WATER * omega), 2 * math.pi / omega
        aa = to_centre.T @ aa @ to_centre / RHO_WATER
        for i in range(6 * n):
            for j in range(6 * n):
                rows1.append(f"{period:.8e} {i + 1} {j + 1} {aa[i, j]:.8e}" + ("" if bb is None else f" {bb[i, j]:.8e}"))
    (folder / "f.1").write_text("\n".join(rows1) + "\n")

    rows3 = []
    heading = math.degrees(math.atan2(wave.direction[1], wave.direction[0]))
    for omega in grid:
        for beta in (heading - 5, heading, heading + 5):
            d = np.array([math.cos(math.radians(beta)), math.sin(math.radians(beta))])
            from fpvsim.environment import wavenumber
            phase = np.exp(1j * wavenumber(omega, DEPTH) * (array.centres().reshape(-1, 2) @ d).repeat(6))
            v = np.conj(to_centre.T @ (excitation(array, omega, DEPTH, d, PANELS) * phase)) / (RHO_WATER * G)
            for i, c in enumerate(v):          # WAMIT uses exp(+iwt), Capytaine exp(-iwt)
                rows3.append(f"{2 * math.pi / omega:.8e} {beta:.6f} {i + 1} {abs(c):.8e} "
                             f"{math.degrees(np.angle(c)):.8e} {c.real:.8e} {c.imag:.8e}")
    (folder / "f.3").write_text("\n".join(rows3) + "\n")

    c = np.zeros((6 * n, 6 * n))
    for i in range(n):
        c[6 * i + 2, 6 * i + 2] = area
        c[6 * i + 3, 6 * i + 3] = c[6 * i + 4, 6 * i + 4] = 2.5**4 / 12 - area * draft * draft / 2
    (folder / "f.hst").write_text("\n".join(f"{i + 1} {j + 1} {c[i, j]:.8e}" for i in range(6 * n) for j in range(6 * n)) + "\n")


def table(count_line, names, count=0):
    return [count_line, " ".join(names), " ".join("(-)" for _ in names)]


def hydrodyn(folder: Path) -> None:
    centres = array.centres().reshape(-1, 2)
    each = lambda v: ", ".join(str(i) for i in v)
    zeros = " ".join(["0"] * 6 * n)
    simple_c, simple_r = " ".join(["0"] * 14), " ".join(["0"] * 18)
    lines = ["HydroDyn", "fpvsim check", "False Echo", "--- FLOATING PLATFORM ---",
             "1 PotMod", "1 ExctnMod", "0 ExctnDisp", "0.1 ExctnCutOff", "0 PtfmYMod", "0 PtfmRefY", "0.01 PtfmYCutOff",
             "36 NExctnHdg", "1 RdtnMod", "20 RdtnTMax", f"{DT} RdtnDT", f"{n} NBody", "1 NBodyMod", '"f" PotFile',
             "1.0 WAMITULEN", f"{each(centres[:, 0])} PtfmRefxt", f"{each(centres[:, 1])} PtfmRefyt",
             f"{each([0] * n)} PtfmRefzt", f"{each([0] * n)} PtfmRefztRot", f"{each([area * draft] * n)} PtfmVol0",
             f"{each([0] * n)} PtfmCOBxt", f"{each([0] * n)} PtfmCOByt", f"{each([0] * n)} NAddDOF",
             "--- 2ND ORDER ---", "0 MnDrift", "0 NewmanApp", "0 DiffQTF", "0 SumQTF",
             "--- ADDITIONAL STIFFNESS AND DAMPING ---", *["0 AddF0"] * (6 * n), *[zeros] * (18 * n),
             "--- STRIP THEORY ---", "0 WaveDisp", "0 AMMod", "0 HstMod", "--- AXIAL ---",
             *table("0 NAxCoef", ["AxCoefID", "AxCd", "AxCa", "AxCp", "AxFDMod", "AxVnCOff", "AxFDLoFSc"]),
             "--- JOINTS ---", *table("0 NJoints", ["JointID", "x", "y", "z", "AxID", "Ovrlp"]),
             "--- CYLINDRICAL ---", *table("0 NPropSetsCyl", ["ID", "D", "t"]),
             "--- RECTANGULAR ---", *table("0 NPropSetsRec", ["ID", "A", "B", "t"]),
             "--- SIMPLE CYL ---", "names", "units", simple_c, "--- SIMPLE REC ---", "names", "units", simple_r,
             "--- DEPTH CYL ---", *table("0 NCoefDpthCyl", ["a"]), "--- DEPTH REC ---", *table("0 NCoefDpthRec", ["a"]),
             "--- MEMBER CYL ---", *table("0 NCoefMembersCyl", ["a"]),
             "--- MEMBER REC ---", *table("0 NCoefMembersRec", ["a"]),
             "--- MEMBERS ---", *table("0 NMembers", ["a"]), "--- FILLED ---", *table("0 NFillGroups", ["a"]),
             "--- MARINE GROWTH ---", *table("0 NMGDepths", ["a"]), "--- MEMBER OUT ---", *table("0 NMOutputs", ["a"]),
             "--- JOINT OUT ---", "0 NJOutputs", "0 JOutLst", "--- OUTPUT ---", "False HDSum", "False OutAll",
             "1 OutSwtch", '"ES18.8e2" OutFmt', '"A18" OutSFmt', "--- CHANNELS ---"]
    for i in range(1, n + 1):
        for part in ("Wvs", "HDS", "Rdt"):
            lines += [f'"B{i}{part}{c}"' for c in ("Fxi", "Fyi", "Fzi", "Mxi", "Myi", "Mzi")]
    (folder / "hd.dat").write_text("\n".join(lines + ["END", ""]))


def seastate(folder: Path) -> None:
    heading = math.degrees(math.atan2(wave.direction[1], wave.direction[0]))
    lines = ["SeaState", "fpvsim check", "False Echo", "--- ENVIRONMENT ---", f"{RHO_WATER} WtrDens", f"{DEPTH} WtrDpth",
             "0 MSL2SWL", "--- SPATIAL ---", "10 X_HalfWidth", "10 Y_HalfWidth", "5 Z_Depth", "5 NX", "5 NY", "5 NZ",
             "--- WAVES ---", "1P0 WaveMod", "0 WaveStMod", "0 WvCrntMod", f"{PERIOD * 48} WaveTMax", "0.05 WaveDT",
             f"{HEIGHT} WaveHs", f"{PERIOD} WaveTp", "1.0 WavePkShp", "0.1 WvLowCOff", "20 WvHiCOff", f"{heading} WaveDir",
             "0 WaveDirMod", "1 WaveDirSpread", "1 WaveNDir", "0 WaveDirRange", "123 WaveSeed(1)", "RANLUX WaveSeed(2)",
             "False WaveNDAmp", '"unused" WvKinFile', "--- 2ND ORDER ---", "False WvDiffQTF", "False WvSumQTF",
             "0 WvLowCOffD", "3 WvHiCOffD", "0.1 WvLowCOffS", "3 WvHiCOffS", "--- CONSTRAINED ---", "0 ConstWaveMod",
             "1 CrestHmax", "60 CrestTime", "0 CrestXi", "0 CrestYi", "--- CURRENT ---", "0 CurrMod", "0 CurrSSV0",
             "0 CurrSSDir", "20 CurrNSRef", "0 CurrNSV0", "0 CurrNSDir", "0 CurrDIV", "0 CurrDIDir",
             "--- MCF ---", "0 MCFD", "--- OUTPUT ---", "False SeaStSum", "2 OutSwtch", '"ES18.8e2" OutFmt',
             '"A18" OutSFmt', "1 NWaveElev", "0 WaveElevxi", "0 WaveElevyi", "0 NWaveKin", "0 WaveKinxi", "0 WaveKinyi",
             "0 WaveKinzi", "--- CHANNELS ---", '"Wave1Elev"', "END", ""]
    (folder / "ss.dat").write_text("\n".join(lines))


def driver(folder: Path) -> None:
    t = np.arange(0, DURATION + DT / 2, DT)
    grow = np.clip(t / 15, 0, 1)
    grow = grow**2 * (3 - 2 * grow)
    moves = grow[:, None] * (motion * np.exp(-1j * w * t)[:, None]).real
    np.savetxt(folder / "prp.dat", np.column_stack([t, np.zeros((len(t), 6)), moves]), fmt="%.10e")
    (folder / "drv.inp").write_text("\n".join([
        "HydroDyn driver", "fpvsim check", "False Echo", "--- ENVIRONMENT ---", f"{G} Gravity", f"{RHO_WATER} WtrDens",
        f"{DEPTH} WtrDpth", "0 MSL2SWL", "--- HYDRODYN ---", '"hd.dat" HDInputFile', '"ss.dat" SeaStateInputFile',
        '"out" OutRootName', "False Linearize", f"{int(DURATION / DT)} NSteps", f"{DT} TimeInterval",
        "--- PRP INPUTS ---", f"{-n} PRPInputsMod", "0 NAddDOF", "0 PtfmRefzt", '"prp.dat" PRPInputsFile',
        "--- STEADY ---", "0 0 0 0 0 0 uPRPInSteady", "0 0 0 0 0 0 uDotPRPInSteady", "0 0 0 0 0 0 uDotDotPRPInSteady",
        "END", ""]))


def main(executable: str, folder: Path) -> None:
    wamit(folder), hydrodyn(folder), seastate(folder), driver(folder)
    done = subprocess.run([executable, "drv.inp"], cwd=folder, capture_output=True, text=True)
    found = [p for p in folder.glob("out*.out") if "HD" in p.name or "HydroDyn" in p.name] or list(folder.glob("out*.out"))
    if done.returncode or not found:
        sys.exit(done.stdout[-3000:] + done.stderr[-1000:] + f"\nfiles: {[p.name for p in folder.iterdir()]}")
    text = found[0].read_text().splitlines()
    head = next(i for i, l in enumerate(text) if l.split()[:1] == ["Time"])
    data = np.array([l.split() for l in text[head + 2:] if l.strip()], float)
    names = text[head].split()
    late = data[:, 0] >= DURATION - 8 * PERIOD
    basis = np.column_stack([np.cos(w * data[late, 0]), np.sin(w * data[late, 0]), np.ones(late.sum())])

    def amplitude(channel):          # value = Re(c exp(-iwt)) = Re(c) cos + Im(c) sin
        c = np.linalg.lstsq(basis, data[late, names.index(channel)], rcond=None)[0]
        return c[0] + 1j * c[1]

    x0, r0 = to_centre.T @ x, to_centre.T @ (w**2 * a @ q + 1j * w * b @ q)
    print("float motion   wave force: OpenFAST / fpvsim   radiation: OpenFAST / fpvsim   total: OpenFAST / needed   error")
    worst = 0.0
    for i in range(n):
        size = {True: np.abs(needed.reshape(n, 6)[:, :3]).max(), False: np.abs(needed.reshape(n, 6)[:, 3:]).max()}
        for d, c in enumerate(("Fxi", "Fyi", "Fzi", "Mxi", "Myi", "Mzi")):
            parts = [amplitude(f"B{i + 1}{p}{c}") for p in ("Wvs", "HDS", "Rdt")]
            j = 6 * i + d
            wave_scale = max(abs(x0.reshape(n, 6)[:, :3] if d < 3 else x0.reshape(n, 6)[:, 3:]).max(), 1e-9)
            error = abs(sum(parts) - needed[j]) / wave_scale
            worst = max(worst, error)
            print(f"{i + 1:5d} {c}   {abs(parts[0]):9.2f} / {abs(x0[j]):9.2f}   {abs(parts[2]):9.2f} / {abs(r0[j]):9.2f}"
                  f"   {abs(sum(parts)):9.2f} / {abs(needed[j]):9.2f}   {error:.1%}")
    print(f"largest imbalance: {worst:.1%} of the wave force")


if __name__ == "__main__":
    if len(sys.argv) > 3:
        Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
        main(sys.argv[1], Path(sys.argv[3]))
    else:
        with tempfile.TemporaryDirectory() as t:
            main(sys.argv[1], Path(t))
