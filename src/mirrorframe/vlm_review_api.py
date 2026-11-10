"""Small explicit API client for blind image reviews, called by annotation pilots.

Loads a local dotenv without executing shell code. Sends only image bytes and
the current question; returns raw response/usage, never automatic acceptance.
"""
import base64
import json
import math
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.request

PROMPT = '''Review the original image and answer ONLY the current question.
Distinguish anatomical left/right from screen left/right. Do not infer anatomy
from screen position alone. If the target, owner or anatomical connection is
ambiguous, return uncertain. Never invent hidden keypoints.
Return a JSON object (no markdown):
{"answer":"left|right|uncertain", "confidence":0.0,
 "owner_description":"short visible description",
 "target_description":"short visible description",
 "owner_box":[x1,y1,x2,y2], "target_box":[x1,y1,x2,y2],
 "reason":"brief visible evidence; explain uncertainty if any"}.
Boxes use normalized coordinates 0..1000, origin top-left; use null if uncertain.
Answer in the reference frame explicitly asked by the question. Use English
descriptions (at most 12 words each) and a reason of at most 40 English words.
'''


def load_config(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, sep, value = line.removeprefix('export ').partition('=')
        if sep:
            values[key.strip()] = value.strip().strip('\"\'')
    for key in ('VLM_API_KEY', 'VLM_BASE_URL', 'VLM_MODEL'):
        if not values.get(key):
            raise ValueError('Missing setting: ' + key)
    return values


def messages(image, question):
    """Public input boundary: no row dictionaries, IDs, paths or labels in payload."""
    if not isinstance(question, str):
        raise TypeError('question must be text')
    mime = mimetypes.guess_type(str(image))[0] or 'image/jpeg'
    data = base64.b64encode(Path(image).read_bytes()).decode()
    return [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': [
        {'type': 'text', 'text': question},
        {'type': 'image_url', 'image_url': {'url': 'data:' + mime + ';base64,' + data}}]}]


def parse_review(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    obj = json.loads(text)
    if obj.get('answer') not in ('left', 'right', 'uncertain'):
        raise ValueError('invalid answer')
    c = obj.get('confidence')
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or not 0 <= c <= 1:
        raise ValueError('invalid confidence')
    for key in ('owner_description', 'target_description', 'reason'):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            raise ValueError('missing description/reason')
    for key in ('owner_box', 'target_box'):
        b = obj.get(key)
        if b is not None and (not isinstance(b, list) or len(b) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1000 for v in b) or
                not (b[0] < b[2] and b[1] < b[3])):
            raise ValueError('invalid normalized box')
    return obj


def review(config, image, question):
    body = dict(model=config['VLM_MODEL'], messages=messages(image, question),
                temperature=0, max_tokens=2200)
    url = config['VLM_BASE_URL'].rstrip('/') + '/chat/completions'
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        'Authorization': 'Bearer ' + config['VLM_API_KEY'], 'Content-Type': 'application/json'})
    start = time.monotonic()
    result = dict(provenance='api_model_review', human_review=None,
                  evidence_verified=False, accepted=False)
    try:
        with urllib.request.urlopen(request, timeout=float(config.get('VLM_TIMEOUT_SECONDS', 60))) as response:
            raw = json.load(response)
            result.update(http_status=response.status, raw=raw)
        result['review'] = parse_review(raw['choices'][0]['message']['content'])
        result['status'] = 'parsed'
    except Exception as exc:
        result.update(status='error', error=type(exc).__name__ + ': ' + str(exc))
        if isinstance(exc, urllib.error.HTTPError):
            result['http_status'] = exc.code
    result['seconds'] = time.monotonic() - start
    # Defensive redaction of any provider text; never serialize config or headers.
    return json.loads(json.dumps(result).replace(config['VLM_API_KEY'], '[REDACTED]'))
