# dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py
from dataset_tools import registry

def test_quad_manifest_valid():
    manifest = registry.load_manifest("quad_mocap_6_12_26")
    assert registry.validate_manifest(manifest) == []
    assert manifest["model_family"] == "quadrotor6dof"
    assert manifest["inputs"] == ["motor1", "motor2", "motor3", "motor4"]
