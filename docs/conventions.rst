Scientific conventions and data contracts
=========================================

Names and units
---------------

Public dimensional names contain their units, and ``i`` denotes an inverse
unit. Thus ``k_iMpc`` is in Mpc^-1 and ``k_ikms`` is in
(km/s)^-1 = s/km. Power names are always capitalized:
``P1D_Mpc`` (Mpc), ``P3D_Mpc`` (Mpc^3), and
``P1D_kms`` (km/s). The conversion ``dkms_diMpc`` has units
(km/s)/Mpc.

The theory boundary converts according to
``k_iMpc = k_ikms * dkms_diMpc`` and
``P1D_kms = P1D_Mpc * dkms_diMpc``. Dimensionless likelihood and
cosmological parameters do not receive a unit suffix.

Data and likelihood arrays
--------------------------

For each redshift bin ``iz``, ``data.k_ikms[iz]`` and
``data.P1D_kms[iz]`` are one-dimensional arrays of the same length.
``data.cov_P1D_kms[iz]`` has shape ``(Nk, Nk)`` and units
(km/s)^2. The corresponding ``full_*`` arrays concatenate bins in the
same order used by the likelihood covariance. Emulator calls use an
Mpc-space wavenumber array with redshift/model on the first axis and
wavenumber on the last.

Emulator inputs, ranges, and uncertainty
----------------------------------------

The emulator's ``emu_params`` sequence is the authoritative input order
when an ordered representation is required; mappings are used otherwise.
``kmax_iMpc`` is the validated upper wavenumber. Values outside emulator
training bounds are extrapolations. Covariance results always describe the
returned P1D vector, have shape ``(N, N)``, and carry squared P1D units;
standard-deviation bands carry P1D units.

Compatibility
-------------

Data objects expose only the canonical attributes (``k_ikms``,
``P1D_kms``, ``cov_P1D_kms``, ``full_P1D_kms``, ``full_cov_P1D_kms``,
``cov_stat_P1D_kms``, ``P1Dsmooth_kms``, ``k_ikms_min``/``k_ikms_max``);
the former ``k_kms``/``Pk_kms`` aliases were removed. Method names such as
``get_p1d_kms`` are unchanged. YAML option names are unchanged, and files
written before the convention (emulator covariances with ``k_Mpc_zk``,
legacy ``fitter_results.npy`` data, LaCE archives) are translated at load
time with :func:`lace.conventions.canonicalize_unit_keys`.
