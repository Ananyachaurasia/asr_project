import string

_CHARACTER_SET = string.ascii_lowercase + "' "
_BLANK_TOKEN = "<blank>"

VOCABULARY = [_BLANK_TOKEN] + list(_CHARACTER_SET)

CHAR_TO_INT_MAP = {char: i for i, char in enumerate(VOCABULARY)}
INT_TO_CHAR_MAP = {i: char for char, i in CHAR_TO_INT_MAP.items()}
CHAR_TO_INDEX = CHAR_TO_INT_MAP
INDEX_TO_CHAR = INT_TO_CHAR_MAP

BLANK_TOKEN = _BLANK_TOKEN
BLANK_INDEX = CHAR_TO_INT_MAP[_BLANK_TOKEN]
VOCAB_SIZE = len(VOCABULARY)


def clean_text(text: str) -> str:
    # Lowercase, keep only valid vocabulary characters, and normalize whitespace.
    lowercased = str(text).lower()
    filtered = "".join(ch for ch in lowercased if ch in _CHARACTER_SET)
    return " ".join(filtered.split())


def normalize_text(text: str) -> str:
    return clean_text(text)


def text_to_sequence(text: str) -> list:
    return [CHAR_TO_INT_MAP[ch] for ch in text]


def encode_text(text: str) -> list:
    return text_to_sequence(clean_text(text))


def sequence_to_text(sequence: list) -> str:
    return "".join(INT_TO_CHAR_MAP.get(idx, "") for idx in sequence)


def decode_indices(indices: list) -> str:
    return "".join(
        INT_TO_CHAR_MAP[idx]
        for idx in indices
        if idx != BLANK_INDEX
    )
