import pathlib
import sys

R = pathlib.Path(__file__).resolve().parents[1]
E1 = R.parent / "motion_adapter_sim_20261113"
for p in (E1 / "tests", E1, R):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA device (run in the GPU smoke)")
