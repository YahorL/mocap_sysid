# dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py
from dataset_tools import validate_format as vf

def test_quad_control_names_allowed():
    assert ("motor1", "motor2", "motor3", "motor4") in vf.VALID_CONTROL_NAME_SETS
    assert ("thrust", "aileron", "elevator", "rudder") in vf.VALID_CONTROL_NAME_SETS
