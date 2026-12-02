"""Closed-vocabulary checks on mask-derived morphology for industrial GRPO."""

import json
import re


PHRASES = {
    "shape": ("elongated", "compact"),
    "orientation": ("horizontal", "vertical", "diagonal"),
}
DIMENSION = {word: key for key, words in PHRASES.items() for word in words}


def response_instruction(type_options):
    """Build a prompt from vocabulary shared across examples, never from target facts."""
    options = sorted(set(type_options), key=str.casefold)
    if len(options) > 1:
        type_instruction = "Choose a type from " + json.dumps(options, ensure_ascii=False) + ", or null if unknown."
    elif options:
        type_instruction = "Give the visible defect's type in English, or null if unknown."
    else:
        type_instruction = "Use null for type."
    return (
        'Inspect the defect in the indicated region. Return exactly one JSON object with keys '
        '"type" and "description". ' + type_instruction + ' For description, use only '
        'these visual terms: elongated or compact for shape; horizontal, vertical, or '
        'diagonal for its long axis in the image. Omit an unclear property. Write one '
        'or more applicable terms in one string separated by commas. Do not include '
        'a location or class name in the description.'
    )


def _distinct_keys(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=_distinct_keys)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"type", "description"}:
        return None
    label, description = obj["type"], obj["description"]
    if label is not None and (not isinstance(label, str) or not label.strip()):
        return None
    if not isinstance(description, str):
        return None
    phrases = re.split(r"\s*(?:[,;]|\band\b)\s*", description.strip().casefold().removesuffix("."))
    claims = {}
    for phrase in phrases:
        key = DIMENSION.get(phrase)
        if not key or key in claims:
            return None
        claims[key] = phrase
    return label, claims


def _canonical_description(claims):
    # Only predicted, whitelisted terms reach the visual verifier. The type, coordinates,
    # candidate index, and annotations do not enter this string.
    words = []
    if "shape" in claims:
        words.append(claims["shape"] + " shape")
    if "orientation" in claims:
        words.append(claims["orientation"] + " long axis")
    return " and ".join(words)


def reference_completion(record):
    """Construct the target response for reward diagnostics only."""
    facts = record["candidates"][record["target_index"]]["attributes"]
    description = ", ".join(facts[key] for key in PHRASES if key in facts)
    return json.dumps({"type": record["defect_type"], "description": description}, ensure_ascii=False)


def score_morphology(text, record):
    """Score verified claims and eligibility for a separate visual retrieval check.

    ``cycle`` measures annotation-only retrieval, never the visual verifier's decision.
    All candidates must be distinguishable from the target on a jointly observed claim.
    Untyped examples omit the class term. Missing and unsupported facts earn no credit.
    """
    candidates = [entry["attributes"] for entry in record["candidates"]]
    target = record["target_index"]
    if len(candidates) < 2 or type(target) is not int or not 0 <= target < len(candidates):
        raise ValueError("Expected a target index and at least two candidates")
    for facts in candidates:
        if not facts or any(value not in PHRASES.get(key, ()) for key, value in facts.items()):
            raise ValueError(f"Invalid candidate attributes: {facts!r}")

    stats = dict(schema=0, correctness=0.0, attribute_accuracy=0.0, type_correct=0,
                 type_graded=int(record["defect_type"] is not None), cycle=0, tied=0,
                 canonical_description="")
    parsed = _parse(text)
    if parsed is None:
        return stats

    label, claims = parsed
    allowed_types = {name.strip().casefold() for name in record["type_options"]}
    if label is not None and label.strip().casefold() not in allowed_types:
        return stats
    facts = candidates[target]
    stats["schema"] = 1
    stats["canonical_description"] = _canonical_description(claims)
    n_matched = sum(facts.get(key) == value for key, value in claims.items())
    # Count each verified target slot once, and give no credit for unsupported extras.
    attr_score = n_matched / len(facts.keys() | claims.keys())
    stats["attribute_accuracy"] = attr_score
    stats["correctness"] = attr_score
    if stats["type_graded"]:
        name = record["defect_type"]
        stats["type_correct"] = int(label is not None and label.strip().casefold() == name.strip().casefold())
        stats["correctness"] = (attr_score + stats["type_correct"]) / 2

    if n_matched == len(claims):
        # A missing annotation is unknown, never a distinguishing feature. Require a
        # positive contradiction on a stated dimension for every competing candidate.
        indistinguishable = any(
            all(key not in other or other[key] == value for key, value in claims.items())
            for index, other in enumerate(candidates) if index != target
        )
        stats["tied"] = int(indistinguishable)
        stats["cycle"] = int(not indistinguishable)
    return stats
