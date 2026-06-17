from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs


def test_load_and_concat_split():
    split = cs.load_quad_split(Path("data/quad_mocap_6_12_26_train.npz"))
    assert split["x"].shape[1] == 13
    assert split["rpm"].shape[1] == 4
    assert split["dt"] > 0
    assert split["x"].shape[0] == split["rpm"].shape[0]
