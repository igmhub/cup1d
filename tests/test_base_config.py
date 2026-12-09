"""``base_config`` in YAML overrides: a variation lists only what it changes."""
import pytest

from cup1d.configuration.args import Args, _read_with_base


def write(path, text):
    path.write_text(text)
    return path


def test_base_chain_and_override(tmp_path):
    write(tmp_path / "base.yaml", "kmax_ikms: 0.07\nfid_cont:\n  HCD_damp1_otype: square\n  n_HCD_damp1: 2\n")
    (tmp_path / "sub").mkdir()
    write(tmp_path / "sub" / "mid.yaml", "base_config: ../base.yaml\nz_min: 2.6\n")
    leaf = write(tmp_path / "sub" / "leaf.yaml", "base_config: mid.yaml\nfid_cont:\n  n_HCD_damp1: 4\n")
    merged = _read_with_base(leaf)
    assert "base_config" not in merged
    assert merged["kmax_ikms"] == 0.07 and merged["z_min"] == 2.6
    # nested sections merge: the leaf changes one key and keeps the others
    assert merged["fid_cont"] == {"HCD_damp1_otype": "square", "n_HCD_damp1": 4}
    args = Args.from_yaml(leaf, verbose=False)
    assert args.fid_cont["HCD_damp1_otype"] == "square" and args.fid_cont["n_HCD_damp1"] == 4
    assert args.z_min == 2.6


def test_base_cycle_raises(tmp_path):
    write(tmp_path / "a.yaml", "base_config: b.yaml\n")
    write(tmp_path / "b.yaml", "base_config: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        _read_with_base(tmp_path / "a.yaml")
