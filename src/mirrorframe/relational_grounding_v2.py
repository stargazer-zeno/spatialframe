"""Accept one exact JSON serialization envelope for automatic grounding.

Called by relational_tool_probe_v2 on untouched model output. Bare JSON and a
single complete Markdown json fence are accepted; trailing prose, multiple
blocks and invalid geometry still fail. The v1 parser and old runs stay frozen.
This does not alter coordinates, prompts, model weights, or gold evidence.
"""
import re
from .relational_grounding import parse_boxes as strict_boxes


def parse_boxes(text):
    if not isinstance(text,str):
        return strict_boxes(text)
    fenced=re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*',text,flags=re.DOTALL)
    return strict_boxes(fenced[1] if fenced else text)
