#!/bin/bash
# The command `validate` runs, timed.
start=$(date +%s.%N)
PYTHONHASHSEED=42 python -c 'import random, numpy, runpy; random.seed(42); numpy.random.seed(42); runpy.run_path("train.py", run_name="__main__")' > train.out 2>&1
rc=$?
end=$(date +%s.%N)
python -c "print('exit $rc seconds %.1f' % ($end - $start))"
