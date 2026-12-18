#!/usr/bin/env python3
# 无噪声 sanity check：复用主实验代码，不复制实现。
import sys
from experiment import main

sys.argv = [
    sys.argv[0],
    "--split", "test",
    "--noise", "0",
    "--seed-start", "3000",
    "--seed-count", "5",
    "--outdir", "results/noiseless",
]
main()
