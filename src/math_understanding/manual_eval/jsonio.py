"""Strict UTF-8 JSON, exact value comparison and RFC 6901 pointers."""

import hashlib
import json
import math
import re
from decimal import Decimal


class Invalid(ValueError):
    """An input failed a structural or integrity check."""


def sha256(data):
    """Fingerprint bytes without normalizing their encoding or line endings."""
    return hashlib.sha256(data).hexdigest()


def _object(pairs):
    """Reject duplicate names before converting pairs to a dictionary."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Invalid("duplicate JSON object key")
    return result


def _decimal(token):
    """Keep the decimal value and reject overflow to a nonfinite float."""
    value = Decimal(token)
    if not math.isfinite(float(value)):
        raise Invalid("nonfinite JSON number")
    return value


def _reject_constant(_token):
    """Reject extensions such as NaN and Infinity."""
    raise Invalid("nonfinite JSON constant")


def strings(value):
    """Yield all JSON string values and object keys."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def load(data):
    """Decode immutable JSON bytes or strict Unicode context text."""
    try:
        source = data.decode("utf-8") if isinstance(data, bytes) else data
        result = json.loads(source, object_pairs_hook=_object, parse_float=_decimal,
                            parse_constant=_reject_constant)
        for value in strings(result):
            value.encode("utf-8")  # JSON escapes can otherwise introduce lone surrogates.
        return result
    except Invalid:
        raise
    except json.JSONDecodeError as error:
        raise Invalid(f"malformed JSON at line {error.lineno}, column {error.colno}") from None
    except (ValueError, RecursionError, ArithmeticError):
        raise Invalid("invalid JSON Unicode, number or nesting") from None


def dump(value):
    """Serialize compact JSON in insertion order without rounding decimals."""
    if isinstance(value, Decimal):
        token = str(value)
        return token if "." in token or "E" in token else token + ".0"
    if isinstance(value, dict):
        return "{" + ",".join(dump(key) + ":" + dump(item) for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(dump, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def exact(left, right):
    """Compare literal JSON values while distinguishing bool, integer and decimal."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
    return left == right


def pointer(*parts):
    """Encode a sequence of object keys or array indices as a JSON pointer."""
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def parts(path):
    """Decode a JSON pointer, rejecting URI fragments and invalid escapes."""
    if path == "":
        return ()
    if not isinstance(path, str) or not path.startswith("/") or re.search(r"~(?![01])", path):
        raise Invalid("invalid RFC 6901 JSON pointer")
    return tuple(part.replace("~1", "/").replace("~0", "~") for part in path[1:].split("/"))


def resolve(root, path):
    """Resolve decoded pointer segments with canonical, in-bounds array indices."""
    for part in path:
        if isinstance(root, dict) and part in root:
            root = root[part]
        elif (isinstance(root, list) and len(part) <= len(str(len(root)))
              and re.fullmatch(r"0|[1-9][0-9]*", part) and int(part) < len(root)):
            root = root[int(part)]
        else:
            raise Invalid("pointer does not resolve to a source value")
    return root
