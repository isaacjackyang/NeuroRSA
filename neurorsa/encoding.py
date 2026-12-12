from collections.abc import Sequence

from .domain import WIDTHS, Values

ZERO, ONE, MASK, PAD, CLS = range(5)
IGNORE = -100
def token_metadata(widths: tuple[int, int, int]) -> dict[str, list[int]]:
    return {
        "position_ids": [0] + [index for width in widths for index in range(width - 1, -1, -1)],
        "field_ids": [0] + [field for field, width in enumerate(widths, start=1) for _ in range(width)],
        "width_ids": [0] + [width for width in widths for _ in range(width)],
    }


def encode(values: Values, widths: tuple[int, int, int] = WIDTHS) -> list[int]:
    tokens = [CLS]
    for value, width in zip(values, widths):
        if value is None:
            tokens.extend([MASK] * width)
        else:
            if not 0 <= value < 1 << width:
                raise ValueError("input does not fit the encoder capacity")
            tokens.extend(map(int, f"{value:0{width}b}"))
    return tokens


def masked_target(tokens: Sequence[int], answer: Values | None,
                  widths: tuple[int, int, int] = WIDTHS) -> list[int]:
    if answer is None:
        return [IGNORE] * len(tokens)
    return [actual if token == MASK else IGNORE for token, actual in zip(tokens, encode(answer, widths))]


def decode(bits: Sequence[int], widths: tuple[int, int, int] = WIDTHS) -> tuple[int, int, int]:
    offset = 1
    values = []
    for width in widths:
        value = 0
        for bit in bits[offset : offset + width]:
            value = (value << 1) | bit
        values.append(value)
        offset += width
    return tuple(values)
