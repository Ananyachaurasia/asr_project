from typing import List, Optional
import torch

from text_utils import INT_TO_CHAR_MAP, VOCABULARY, BLANK_INDEX


def get_best_path(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError("Expected logits shape (batch, time, classes).")
    if logits.size(-1) != len(VOCABULARY):
        raise ValueError(f"Expected {len(VOCABULARY)} output classes.")
    return torch.argmax(logits, dim=-1)


def merge_repeated(sequence: torch.Tensor) -> list:
    merged_sequence = []
    previous_char_idx = -1
    for char_idx in sequence.tolist():
        if char_idx != previous_char_idx:
            merged_sequence.append(char_idx)
        previous_char_idx = char_idx
    return merged_sequence


def remove_blank(merged_sequence: list) -> list:
    return [idx for idx in merged_sequence if idx != BLANK_INDEX]


def greedy_decode(
    logits: torch.Tensor,
    output_lengths: Optional[torch.Tensor] = None
) -> List[str]:
    best_path = get_best_path(logits)
    decoded_texts = []

    for i, sequence in enumerate(best_path):
        if output_lengths is not None:
            valid_len = int(output_lengths[i].item())
            sequence = sequence[:valid_len]

        merged = merge_repeated(sequence)
        final_indices = remove_blank(merged)
        decoded_texts.append("".join(INT_TO_CHAR_MAP[idx] for idx in final_indices))

    return decoded_texts
