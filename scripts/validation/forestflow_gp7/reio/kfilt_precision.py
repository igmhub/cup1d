"""Precision of the filtering-scale integral vs the number of sigma_T evaluations.
I(z) = (3/a) int_{a_r}^{a} da' a' sigT^2(a') [1 - sqrt(a'/a)],  k_F,filt ∝ I^-1/2 (cosmology factor cancels in ratios).
sigT constant above z=4.5 -> that part is analytic; [a(4.5), a(z)] by trapezoid (uniform in a) or Gauss-Legendre with n points.
Histories: smooth (cubic in ln(1+z) fitted to mpg_central's sigT, as cup1d's polynomial histories) and the training
convention (piecewise linear in z between snapshots)."""
import numpy as np
H = np.load("/global/cfs/projectdirs/desi/users/jjchaves/packages/LaCE/data/sim_suites/Australia20/IGM_histories.npy", allow_pickle=True).item()
key = "mpg_central" if "mpg_central" in H else "mpg_0_0"; h = H[key]; zs, sg = np.array(h["z"]), np.array(h["sigT_kms"])
cf = np.polyfit(np.log(1 + zs), sg, 3)
smooth = lambda z: np.polyval(cf, np.log(1 + np.minimum(z, 4.5)))
plin = lambda z: np.interp(np.minimum(z, 4.5), zs[::-1], sg[::-1])
ZR, ZC = 15.0, 4.5
def upper(a, s45):   # analytic: int_{a_r}^{a45} a' [1 - sqrt(a'/a)] da' * s45^2
    ar, a4 = 1 / (1 + ZR), 1 / (1 + ZC); F = lambda u: u ** 2 / 2 - u ** 2.5 / (2.5 * np.sqrt(a))
    return s45 ** 2 * (F(a4) - F(ar))
def I(z, sig, n, rule):
    a = 1 / (1 + z); a4 = 1 / (1 + ZC)
    if rule == "trap":
        u = np.linspace(a4, a, n); f = u * sig(1 / u - 1) ** 2 * (1 - np.sqrt(u / a)); low = np.trapezoid(f, u)
    else:
        x, w = np.polynomial.legendre.leggauss(n); u = a4 + (a - a4) * (x + 1) / 2
        low = np.sum(w * u * sig(1 / u - 1) ** 2 * (1 - np.sqrt(u / a))) * (a - a4) / 2
    return 3 / a * (low + upper(a, sig(4.5)))
zq = np.array([2.2, 2.6, 3.0, 3.4, 3.8, 4.2])
for name, sig in (("smooth (polynomial)", smooth), ("piecewise linear", plin)):
    ref = np.array([I(z, sig, 200001, "trap") for z in zq])
    print(f"{name}: max |relative error| of k_F,filt over z = {zq.min()}-{zq.max()}")
    for rule, ns in (("trap", (5, 10, 20, 50, 100, 200)), ("gauss", (2, 3, 4, 6, 8, 12))):
        print(f"   {rule:5s} " + "  ".join(f"n={n}: {np.max(abs((np.array([I(z, sig, n, rule) for z in zq]) / ref) ** -0.5 - 1)):.1e}" for n in ns))
