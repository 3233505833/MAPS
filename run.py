import subprocess
import os
import shutil
s = os.getcwd()
import numpy as np
import random

seeds = [random.randint(0, 100000) for _ in range(10)]
for seed in seeds:
    subprocess.run(
        [
            "python", "meta_tree.py",
            "--train_file=../cuid_data/train_meta_data.npy",
            "--test_file=../cuid_data/test_meta_data.npy",
            f"--train_test_split_seed={seed}"
        ]
    )