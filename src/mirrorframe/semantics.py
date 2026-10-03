import re

RELATIONS = {"left", "right", "left_front", "right_front", "left_hind", "right_hind", "unknown"}


def canonical(value):
    if not isinstance(value, str):
        raise ValueError("relation must be text")
    value = re.sub(r"^[A-D]\s*\.\s*", "", value.strip(), flags=re.I).lower()
    value = re.sub(r"[ _-]+", " ", value)
    value = re.sub(r"\b(rear|back|posterior)\b", "hind", value)
    value = re.sub(r"\s+(leg|limb|paw|hoof)$", "", value).replace(" ", "_")
    if value not in RELATIONS:
        raise ValueError(f"unsupported relation: {value!r}")
    return value


def option_map(options):
    result = {}
    for option in options:
        match = re.fullmatch(r"([A-D])\s*\.\s*(.+)", option.strip())
        if not match or match[1] in result:
            raise ValueError("invalid or duplicate option letter")
        relation = canonical(match[2])
        if relation == "unknown" or relation in result.values():
            raise ValueError("ambiguous option semantics")
        result[match[1]] = relation
    if len(result) not in (2, 4):
        raise ValueError("expected 2 or 4 options")
    return result


def project_option(relation, options):
    relation = canonical(relation)
    mapping = option_map(options)
    if relation == "unknown":
        return None
    matches = [key for key, value in mapping.items() if value == relation]
    if len(matches) != 1:
        raise ValueError("no unique option for relation")
    return matches[0]


def gold_relation(row):
    if "semantic_answer" in row:
        return canonical(row["semantic_answer"])
    mapping = option_map(row["options"])
    if row["answer"] not in mapping:
        raise ValueError("gold letter is absent from options")
    return mapping[row["answer"]]

