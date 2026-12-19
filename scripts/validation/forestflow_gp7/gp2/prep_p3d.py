"""Jacobian of ln P3D (cells inside the fit mask, k3d<4.5) w.r.t. the 8 standardized coefficients, and the baseline-fit P3D."""
import dataclasses, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch, model_one, _as_dict
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True))
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
b = SnapshotBatch(**{f.name: C[f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C["fz"]))
om, osd = C["om"], C["osd"]
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
fit3, _ = predict_batch(geo, b, phys(C["y_joint"]))
gj = _as_dict(geo, jnp); omj, osdj = jnp.asarray(om), jnp.asarray(osd)
def lnp3(yt, linP3, linP1, fz):
    t = yt * osdj + omj; p = t.at[0].set(-jnp.exp(t[0])).at[4].set(jnp.exp(t[4]))
    return jnp.log(jnp.abs(model_one(gj, p, linP3, linP1, fz, xp=jnp)[0]))
jac = jax.jit(jax.vmap(jax.jacfwd(lnp3)))
J3 = np.concatenate([np.asarray(jac(*(jnp.asarray(a[i:i + 64]) for a in (C["y_joint"], C["linP3"], C["linP1"], C["fz"])))) for i in range(0, len(C["fz"]), 64)])
np.savez(f"{G2}/cache_p3d.npz", J3=J3, mask3=C["mask3"], fit3=np.asarray(fit3)); print(J3.shape, np.asarray(fit3).shape)
