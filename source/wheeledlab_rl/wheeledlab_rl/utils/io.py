import os
import pickle


def dump_pickle(filename, data):
    """Save an object with pickle. Isaac Lab 3.x no longer provides this function."""
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(data, f)


def load_pickle(filename):
    """Load an object saved with `dump_pickle`. Only open files you trust: pickle can run code."""
    with open(filename, "rb") as f:
        return pickle.load(f)
