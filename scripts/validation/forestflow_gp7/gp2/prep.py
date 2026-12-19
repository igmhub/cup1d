"""Cache for the GP option study: inputs/targets (gp_data), fit geometry and snapshot batches (all 1672 rows +
mpg_reio), baseline-fit P1D, and the Jacobian of ln P1D (k 1-5.5) w.r.t. the 8 transformed coefficients per row."""
import sys, dataclasses, numpy as np
sys.path.insert(0, "/pscratch/sd/j/jjchaves/ff_small_scales/gp")
import gp_data
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.fitting import ArinyoFitter
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch, model_one, _as_dict
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
D = gp_data.load(); tr = D["transform"]; OUT = gp_data.OUTPUTS
so = tr.stand_output; om = np.array([so["mean"][n] for n in OUT]); osd = np.array([so["std"][n] for n in OUT])
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
ref = tr.transf_stand({n: D["targets"]["joint"][:5, i] for i, n in enumerate(OUT)}, type_stand="output", direct=False)
assert np.allclose(np.column_stack([ref[n] for n in OUT]), phys(D["targets"]["joint"][:5]))
archive = GadgetArchive3D(average="both")
snaps = list(archive.training_data) + archive.get_testing_data("mpg_central") + archive.get_testing_data("mpg_seed")
f = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0); geo = FitGeometry.from_fitter(f, snaps[0]); b = SnapshotBatch.from_snapshots(f, geo, snaps)
assert [tuple(l) for l in b.labels] == [tuple(l) for l in D["labels"]]
rs = archive.get_testing_data("mpg_reio"); rb = SnapshotBatch.from_snapshots(f, geo, rs)
rt = tr.transf_stand({n: np.array([r[n] for r in rs], float) for n in gp_data.INPUTS}, type_stand="input", direct=True)
rx = np.column_stack([rt[n] for n in gp_data.INPUTS])
_, fit1 = predict_batch(geo, b, phys(D["targets"]["joint"]))
rfit = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/fits/k3d4.5_k1d6.0_mpg_reio/joint_compare_5543333_1.npz", allow_pickle=True))["model1_5543333_1"]
k = geo.k1d; ksel = (k >= 1) & (k < 5.5)
gj = _as_dict(geo, jnp); omj, osdj = jnp.asarray(om), jnp.asarray(osd)
def lnp1d(yt, linP3, linP1, fz):
    t = yt * osdj + omj
    p = t.at[0].set(-jnp.exp(t[0])).at[4].set(jnp.exp(t[4]))
    return jnp.log(model_one(gj, p, linP3, linP1, fz, xp=jnp)[1])[ksel]
jac = jax.jit(jax.vmap(jax.jacfwd(lnp1d)))
J = np.concatenate([np.asarray(jac(*(jnp.asarray(a[i:i + 128]) for a in (D["targets"]["joint"], b.linP3, b.linP1, b.fz))))
                    for i in range(0, len(b), 128)])
g = dataclasses.asdict(geo); bb = {kk: v for kk, v in dataclasses.asdict(b).items() if kk != "labels"}
rbb = {"r_" + kk: v for kk, v in dataclasses.asdict(rb).items() if kk != "labels"}
np.savez("/pscratch/sd/j/jjchaves/ff_small_scales/gp2/cache.npz", x=D["x"], y_joint=D["targets"]["joint"], y_fixp3d=D["targets"]["fixp3d"],
         sims=D["sims"], train=D["train"], labels=np.array(D["labels"], dtype=object), om=om, osd=osd, rx=rx,
         reio_z=np.array([float(r["z"]) for r in rs]), fit1=fit1, rfit=rfit, J=J, ksel=ksel,
         **{"g_" + kk: np.asarray(v, dtype=object if kk == "p3d_shape" else None) for kk, v in g.items()}, **bb, **rbb, allow_pickle=True)
print("cache written", J.shape)
