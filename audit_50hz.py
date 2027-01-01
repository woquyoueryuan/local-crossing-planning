"""Replan two synthetic merge examples and check the same holds at 10 and 50 Hz."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_synthetic import verify
from scripts import run_tits_revision_experiments as rev
from scripts.grid import Capture, measure
import numpy as np
import torch


def main():
    verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = rev.build_static_env_lib()
    rev._init_worker(str(lib))
    for seed,expected in [(93006,0.0588114952),(93010,0.0194594077)]:
        row = rev.run_episode(rev._G_NET, rev._G_REFS, 'Envelope', 'onramp_merge',
                              'shift_sensor', seed, None, None, Capture, lib)
        ten, fifty, err = measure(Capture.instance)
        np.testing.assert_allclose([ten,ten],[expected,row['min_clearance']],rtol=1e-6,atol=1e-6)
        if not (ten>1e-4 and fifty<=1e-4 and err<1e-8):
            raise AssertionError((seed,ten,fifty,err))
        print(f'S2 seed {seed}, sensor shift. Minimum clearance at 10 Hz = {ten:.6f} m, at 50 Hz = {fifty:.6f} m.')


if __name__ == '__main__':
    main()
