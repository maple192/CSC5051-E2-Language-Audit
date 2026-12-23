"""在 Colab 里调用本文件，默认不会发出请求。"""

import sys
from doubao import run_in_colab
from prepare_inputs import full_jobs, load_private_bank

if __name__ == "__main__":
    if sys.argv[1:] != ["--new-run"]:
        raise SystemExit("Use run_audit.py for saved results. New requests require --new-run.")
    jobs = full_jobs(load_private_bank())
    run_in_colab(jobs)
