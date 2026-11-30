"""Box-verification rewards and token masks for multi-domain industrial GRPO."""
import re

from task import parse


MODES = ("grpo", "response-level-box-grpo", "evidence-aware-grpo")
BOX_REWARD_WEIGHT = 0.25


def grade_completion(mode, tokenizer, ids, gold, options, verify_box=None):
    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    text = decode(ids)
    prediction, valid_format, items = parse(text, options)
    correct = int(prediction == gold)
    reward = 0.9 * correct + 0.1 * int(valid_format)
    gates = [0] * len(ids)
    stats = dict(correct=correct, format=int(valid_format), proposed_boxes=len(items),
                 supported=0, unsupported=0, unjudged=0, box_score=0.0)
    if mode not in MODES:
        raise ValueError(f"Invalid reward mode: {mode}")
    if mode == "grpo" or not valid_format or not items:
        return reward, gates, stats

    # The verifier sees only a proposed box and the query image, never the gold choice.
    verdicts = []
    for start, end, box in items:
        decision = verify_box(box)
        if decision is None:
            stats["unjudged"] += 1
            continue
        stats["supported" if decision else "unsupported"] += 1
        start = text.index("[", start, end)
        end = text.index("]", start, end) + 1
        verdicts.append((start, end, 1 if decision else -1))
    stats["box_score"] = (stats["supported"] - stats["unsupported"]) / len(items)
    if mode == "response-level-box-grpo":
        return reward + BOX_REWARD_WEIGHT * stats["box_score"], gates, stats

    if verdicts:
        # Decode actual sampled prefixes: re-tokenizing the string could produce
        # a different BPE segmentation. Ambiguous byte boundaries stay neutral.
        boundaries = [0]
        for n in range(1, len(ids) + 1):
            prefix = decode(ids[:n])
            boundaries.append(len(prefix) if text.startswith(prefix) else None)
        for i, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            if left is None or right is None or right <= left:
                continue
            for start, end, sign in verdicts:
                if start <= left and right <= end and re.search(r"[0-9]", text[left:right]):
                    gates[i] = sign
                    break
    return reward, gates, stats


def credit_weights(advantage, gates):
    """Preserve task credit except at coordinates whose verifier sign conflicts."""
    return [0.0 if gate * advantage < 0 else advantage for gate in gates]
