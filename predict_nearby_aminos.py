"""Jointly predict the residues flanking beta6 of the beta-globin chain with a masked LM.

Two bugs that invalidated earlier output are fixed here (see SCIENCE_REVIEW.md 3.2 and 3.3):

  1. The mask slice used to *insert* `num_left_masks + num_right_masks` new positions rather
     than masking the existing flanking residues, so a 147-residue input became a 151-residue
     insertion mutant. `artifacts/nearby_aminos.txt` is stale output from that bug.
  2. Candidates were scored by feeding the *filled* sequence back in and reading the logit of
     the token at that position. A BERT MLM head copies a visible token, so every candidate
     scored ~0.96/position and the ranking was noise. Scoring is now a proper
     pseudo-log-likelihood: each position is re-masked while the others stay filled.

What this is good for: telling you which positions around beta6 are substitution-tolerant.
It is NOT a polymerization model and it cannot tell you whether a substitution is
anti-sickling -- use predict_patch_from_structure.py for the structural question.
"""

import itertools

import torch
from tqdm import tqdm

from shared.loader import model, tokenizer
from shared.savers import save_scored_sequences

# HbS beta-globin, including the initiator Met (so index 6 == mature beta6).
HBS_WITH_MET = "MVHLTPVEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"


def build_masked_sequence(seq, target_index, num_left_masks, num_right_masks):
    """Mask the residues flanking `target_index`, keeping the sequence length unchanged."""
    if target_index - num_left_masks < 0:
        raise ValueError("num_left_masks runs off the N-terminus")
    if target_index + 1 + num_right_masks > len(seq):
        raise ValueError("num_right_masks runs off the C-terminus")

    masked = (
        seq[: target_index - num_left_masks]
        + ["[MASK]"] * num_left_masks
        + [seq[target_index]]
        + ["[MASK]"] * num_right_masks
        + seq[target_index + 1 + num_right_masks :]
    )
    assert len(masked) == len(seq), (
        f"masking changed the sequence length ({len(seq)} -> {len(masked)}); "
        "this is the insertion bug from SCIENCE_REVIEW.md 3.2"
    )
    return masked


def pseudo_log_likelihood(input_ids, positions, token_ids, mask_token_id):
    """Sum of log P(token at p | everything else, p masked) over `positions`.

    One forward pass per position. Re-masking is the point: without it the model sees the
    token it is being asked to predict.
    """
    total = 0.0
    for pos, token_id in zip(positions, token_ids):
        probe = input_ids.clone()
        probe[0, pos] = mask_token_id
        with torch.no_grad():
            logits = model(input_ids=probe).logits[0]
        total += torch.log_softmax(logits[pos], dim=-1)[token_id].item()
    return total


def predict_nearby_aminos(
    seq=None,
    target_index=6,
    num_left_masks=2,
    num_right_masks=2,
    top_k=3,
    expect_residue="V",
    save=True,
):
    seq = list(HBS_WITH_MET) if seq is None else list(seq)

    if expect_residue is not None and seq[target_index] != expect_residue:
        raise ValueError(
            f"seq[{target_index}] is {seq[target_index]!r}, expected {expect_residue!r}. "
            "The default sequence includes the initiator Met, so 0-based index 6 is mature "
            "beta6; drop the Met and this index no longer points at the sickle residue."
        )

    masked = build_masked_sequence(seq, target_index, num_left_masks, num_right_masks)
    inputs = tokenizer(" ".join(masked), return_tensors="pt")
    mask_token_id = tokenizer.mask_token_id
    mask_positions = (
        (inputs["input_ids"] == mask_token_id).nonzero(as_tuple=True)[1].tolist()
    )
    assert len(mask_positions) == num_left_masks + num_right_masks

    # Top-k candidates per masked position, from the all-masked context.
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    topk_tokens = [
        torch.topk(logits[pos].softmax(dim=-1), top_k).indices.tolist()
        for pos in mask_positions
    ]

    combinations = list(itertools.product(*topk_tokens))

    scored_sequences = []
    for combo in tqdm(combinations, desc="Scoring combinations (pseudo-log-likelihood)"):
        filled = inputs["input_ids"].clone()
        for pos, token_id in zip(mask_positions, combo):
            filled[0, pos] = token_id
        score = pseudo_log_likelihood(filled, mask_positions, combo, mask_token_id)
        sequence = tokenizer.decode(filled[0], skip_special_tokens=True)
        scored_sequences.append((score, sequence, combo))

    scored_sequences.sort(reverse=True, key=lambda x: x[0])

    if save:
        save_scored_sequences(scored_sequences)
    return scored_sequences


def main():
    scored_sequences = predict_nearby_aminos()

    print("Top joint predictions (pseudo-log-likelihood, higher is better):")
    for score, seq, tokens in scored_sequences[:5]:
        token_strs = [tokenizer.decode([t]).replace(" ", "") for t in tokens]
        n_residues = len(seq.replace(" ", ""))
        print(f"Score: {score:.4f} | len: {n_residues} | Tokens: {token_strs}")
        print(f"  {seq}")

    return scored_sequences


if __name__ == "__main__":
    main()
