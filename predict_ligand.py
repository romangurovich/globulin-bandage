"""Enumerate short peptide candidates from predicted residues.

WARNING -- this is kept for provenance, not because it is a design method.
See SCIENCE_REVIEW.md section 6: enumerating every 2-3mer that starts with a predicted
residue applies no scoring and no structural constraint, and short peptides will neither
cross the red-cell membrane nor survive plasma proteases. For real candidate generation,
dock a fragment library against the contact identified by predict_patch_from_structure.py.
"""

import itertools

from shared.loader import tokenizer
from shared.savers import load_scored_sequences

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def generate_ligands(start_aa, min_len=2, max_len=4):
    ligands = []
    for length in range(min_len, max_len + 1):
        for combo in itertools.product(AMINO_ACIDS, repeat=length - 1):
            ligands.append(start_aa + "".join(combo))
    return ligands


def display_ligands(scored_sequences, n=5):
    print("Top joint predictions and enumerated peptide candidates:")
    print("(NOTE: the peptide list is unranked combinatorial enumeration, not a prediction.)")
    for score, seq, tokens in scored_sequences[:n]:
        token_strs = [tokenizer.decode([t]).replace(" ", "") for t in tokens]
        print(f"Score: {score:.4f} | Tokens: {token_strs}")
        for aa in token_strs:
            ligands = generate_ligands(aa, min_len=2, max_len=3)
            print(f"  {len(ligands)} peptides start with {aa}, e.g. {ligands[:5]}")


def main():
    scored_sequences = load_scored_sequences()
    display_ligands(scored_sequences)


if __name__ == "__main__":
    main()
