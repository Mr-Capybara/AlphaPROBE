"""Export this repository's frozen PLAN10 pool using native expressions."""
import json
from alphax_benchmark.plan10_export import main


def load_pool(path):
    raw = json.loads(path.read_text())
    from run_adaptive_combination import load_alpha_pool
    return raw['exprs'], load_alpha_pool(raw)[0]


if __name__ == '__main__':
    main(load_pool)
