import os
import pickle

DEFAULT_PATH = "artifacts/scored_sequences.pkl"


def save_scored_sequences(scored_sequences, filename=DEFAULT_PATH):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(scored_sequences, f)


def load_scored_sequences(filename=DEFAULT_PATH):
    with open(filename, "rb") as f:
        return pickle.load(f)
