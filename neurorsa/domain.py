from functools import lru_cache
from hashlib import shake_256
from math import isqrt
import re

WIDTHS = (8, 8, 16)
MODULUS_PROFILES = (16, 128, 256, 512, 1024, 2048, 3072, 4096)
ADAPTIVE_FACTOR_BITS = (16, 32, 64)
MODEL_MODULUS_PROFILES = tuple(sorted(set(MODULUS_PROFILES) | set(ADAPTIVE_FACTOR_BITS)))
EXACT_PRIMALITY_BITS = 16
FIELD_NAMES = ("a", "b", "c")
PATTERNS = {
    (True, True, False): "forward",
    (False, False, True): "reverse",
    (False, True, True): "complete_a",
    (True, False, True): "complete_b",
    (True, True, True): "validate",
}
PUBLIC_TASK = {"forward": "multiply", "reverse": "factor"}
TASKS = tuple(PUBLIC_TASK.get(task, task) for task in PATTERNS.values()) + ("classify",)
MAX_DECIMAL_DIGITS = len(str(1 << max(MODULUS_PROFILES)))

Values = tuple[int | None, int | None, int | None]


def parse_values(a: str | None, b: str | None, c: str | None) -> Values:
    values = []
    for field, value in zip(FIELD_NAMES, (a, b, c)):
        if value is None:
            values.append(None)
        elif not isinstance(value, str) or not re.fullmatch(rf"-?[0-9]{{1,{MAX_DECIMAL_DIGITS}}}", value):
            raise ValueError(f"{field} must be a decimal string of at most {MAX_DECIMAL_DIGITS} digits")
        else:
            values.append(int(value))
    result = tuple(values)
    task_for(result)
    return result


def task_for(values: Values) -> str:
    pattern = tuple(value is not None for value in values)
    try:
        return PATTERNS[pattern]
    except KeyError as exc:
        raise ValueError("supply A and B, C alone, either factor with C, or all three values") from exc


def capacity_exceeded(values: Values, widths: tuple[int, int, int] = WIDTHS) -> bool:
    return any(value is not None and value >= 1 << width for value, width in zip(values, widths))


def is_prime(value: int) -> bool:
    if value < 2 or value % 2 == 0:
        return value == 2
    if value.bit_length() <= EXACT_PRIMALITY_BITS:
        return all(value % divisor for divisor in range(3, isqrt(value) + 1, 2))
    return probable_prime(value)


@lru_cache(maxsize=4096)
def probable_prime(value: int) -> bool:
    for divisor in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % divisor == 0:
            return False
    exponent = value - 1
    shifts = (exponent & -exponent).bit_length() - 1
    odd = exponent >> shifts
    encoded = value.to_bytes((value.bit_length() + 7) // 8, "big")
    for index in range(24):
        witness = shake_256(encoded + bytes([index])).digest(len(encoded) + 16)
        base = 2 + int.from_bytes(witness, "big") % (value - 3)
        result = pow(base, odd, value)
        if result in (1, exponent):
            continue
        for _ in range(shifts - 1):
            result = result * result % value
            if result == exponent:
                break
        else:
            return False
    return True


def invalid_reason(values: Values) -> str | None:
    a, b, c = values
    for factor in (a, b):
        if factor is not None and not is_prime(factor):
            return "invalid_factor"
    if a is not None and a == b:
        return "equal_factors"
    if c is None:
        return None
    if a is not None and b is not None:
        return "product_mismatch" if a * b != c else None
    if (c < 6 or isqrt(c) ** 2 == c or (c.bit_length() <= EXACT_PRIMALITY_BITS and is_prime(c))
        or any(c % n == 0 for n in (4, 9, 30, 105))):
        return "invalid_product"
    factor = a if a is not None else b
    if factor is not None:
        quotient, remainder = divmod(c, factor)
        if remainder or quotient == factor or not is_prime(quotient):
            return "invalid_product_for_factor"
    return None


def is_valid_candidate(values: tuple[int, int, int]) -> bool:
    a, b, c = values
    return a != b and a * b == c and is_prime(a) and is_prime(b)
