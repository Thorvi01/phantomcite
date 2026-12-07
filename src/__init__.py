import os
import sys

# on macOS torch and faiss each bring their own openmp and crash together, so stick to one thread
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
