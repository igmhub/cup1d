"""Training data for the Arinyo GPs: 30 MP-Gadget sims + mpg_central (as forest_mpg_gp), inputs from the archive,
targets from (a) the baseline joint-z fit (cut 4.5/6, degrees 5,5,4,3,3,3,3,1), (b) the stored arinyo_fixp3d fits.
Transform: the one stored in forest_mpg_gp (same as forest_mpg_cinn)."""
import numpy as np
from forestflow.conventions import ARINYO_PARAMETER_NAMES
INPUTS = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
OUTPUTS = tuple(ARINYO_PARAMETER_NAMES)
FITS = "/pscratch/sd/j/jjchaves/ff_small_scales/fits/k3d4.5_k1d6.0"

def logtau_column(mF, train_mask=None, stats=None):
    """Standardized log(tau_eff) = log(-ln mF) replacing the mF input; stats=(mean, std) from the training rows."""
    lt = np.log(-np.log(np.asarray(mF, float)))
    if stats is None:
        stats = (lt[train_mask].mean(), lt[train_mask].std())
    return (lt - stats[0]) / stats[1], stats

def load(logtau=False):
    from forestflow.archive.gadget_archive import GadgetArchive3D
    from forestflow.emulator.loading import load_emulator
    d = dict(np.load(f"{FITS}/joint_compare_5543333_1.npz", allow_pickle=True))
    archive = GadgetArchive3D(average="both")
    records = list(archive.training_data) + archive.get_testing_data("mpg_central") + archive.get_testing_data("mpg_seed")
    key = lambda sim, z, resc: (str(sim), round(float(z), 3), int(resc))
    rec = {key(r["sim_label"], r["z"], r["ind_rescaling"]): r for r in records}
    labels = d["labels"]
    rows = [rec[key(l[0], l[1], l[2])] for l in labels]
    transform = load_emulator("forest_mpg_gp").transform
    phys_in = {n: np.array([r[n] for r in rows], float) for n in INPUTS}
    tin = transform.transf_stand(phys_in, type_stand="input", direct=True)
    x = np.column_stack([tin[n] for n in INPUTS])
    def tout(params):
        t = transform.transf_stand({n: params[:, i] for i, n in enumerate(OUTPUTS)}, type_stand="output", direct=True)
        return np.column_stack([t[n] for n in OUTPUTS])
    stored = np.array([[r["arinyo_fixp3d"][n] for n in OUTPUTS] for r in rows], float)
    targets = {"joint": tout(d["params_5543333_1"]), "fixp3d": tout(stored), "individual": tout(d["params_ind"])}
    sims = np.array([str(l[0]) for l in labels])
    train = sims != "mpg_seed"
    lt_stats = None
    if logtau:
        x = x.copy(); x[:, 2], lt_stats = logtau_column(phys_in["mF"], sims != "mpg_seed")
    return dict(x=x, lt_stats=lt_stats, targets=targets, sims=sims, train=train, labels=labels, transform=transform, phys_in=phys_in)
