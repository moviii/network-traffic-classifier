import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import add_targets


def test_add_targets_maps_binary_and_multiclass_labels():
    labels = ["smurf", "normal", "ipsweep", "ftp_write", "perl"]

    targets = add_targets(pd.DataFrame({"label": labels}))

    assert targets["attack_category"].tolist() == ["dos", "normal", "probe", "r2l", "u2r"]
    assert targets["is_attack"].tolist() == [1, 0, 1, 1, 1]
