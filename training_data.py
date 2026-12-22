"""Small, synthetic Python examples for teaching the review model."""

from textwrap import dedent


FAMILIES = {
    "nested_lookup": (1, """
        def find_{n}(items, targets):
            found = []
            for item in items:
                for target in targets:
                    if item == target:
                        found.append(item)
            return found
    """),
    "nested_pairs": (1, """
        def pairs_{n}(values):
            pairs = []
            for first in values:
                for second in values:
                    pairs.append((first, second))
            return pairs
    """),
    "repeated_sort": (1, """
        def rank_{n}(groups, values):
            result = []
            for group in groups:
                result.append(sorted(values)[0] if values else None)
            return result
    """),
    "repeat_sum": (1, """
        def totals_{n}(groups, values):
            result = []
            for group in groups:
                result.append(sum(values))
            return result
    """),
    "repeated_max": (1, """
        def peaks_{n}(groups, values):
            result = []
            for group in groups:
                result.append(max(values) if values else None)
            return result
    """),
    "single_pass": (0, """
        def positive_{n}(values):
            result = []
            for value in values:
                if value > 0:
                    result.append(value)
            return result
    """),
    "set_lookup": (0, """
        def lookup_{n}(items, targets):
            allowed = set(targets)
            result = []
            for item in items:
                if item in allowed:
                    result.append(item)
            return result
    """),
    "cached_sort": (0, """
        def rank_{n}(groups, values):
            ordered = sorted(values)
            result = []
            for group in groups:
                result.append(ordered[0] if ordered else None)
            return result
    """),
    "cached_sum": (0, """
        def totals_{n}(groups, values):
            total = sum(values)
            result = []
            for group in groups:
                result.append(total)
            return result
    """),
    "simple_expression": (0, """
        def square_{n}(value):
            return value * value
    """),
}

# Families, rather than individual variants, are held out for evaluation.
HOLDOUT_FAMILIES = {"nested_pairs", "repeat_sum", "set_lookup", "cached_sort"}


def examples():
    """Return deterministic examples with labels and family-based splits."""
    return [
        {
            "family": family,
            "split": "test" if family in HOLDOUT_FAMILIES else "train",
            "label": label,
            "code": dedent(template).strip().format(n=variant),
        }
        for family, (label, template) in FAMILIES.items()
        for variant in range(5)
    ]
