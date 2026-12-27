"""Prepare an isolated question-only export and seal the MQ73 prompt.

python -B scripts/mq73_blind.py MQ72 NEW
The controller receives only questions.json and the fixed action schema.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq64_data import archive

SEED = 20261227
OBS = "aadc26a9347f6f8c55cc771f112660a6c41a24eeec3c130ca0b2707503ba78f7"
POL = "a9d1bc9c543169bbaa098568799241eea782666e52151748b96e5b5a977ca756"
PROTO = Path(__file__).resolve().parents[1]/"reports/mq73_blind/protocol.md"

# Tool identifiers are fixed independently of each question. The model sees
# physical measurements and directions, never the symbolic implementation.
MENU = (
    ("hand", "up", "hand with the higher center"),
    ("hand", "face", "hand closest to the nose"),
    ("hand", "waist", "hand closest to either hip"),
    ("hand", "knee", "hand closest to either knee"),
    ("foot", "up", "foot with the higher center"),
    ("foot", "down", "foot with the lower center"),
    ("foot", "raised_heel", "foot with a greater heel elevation relative to its toes"),
    ("foot", "bent", "foot on the side with greater knee flexion"),
    ("foot", "straight", "foot on the side with less knee flexion"),
    ("leg", "up", "leg with the higher ankle"),
    ("leg", "down", "leg with the lower ankle"),
    ("leg", "bent", "leg with greater knee flexion"),
    ("leg", "straight", "leg with less knee flexion"),
    ("leg", "raised_heel", "leg with a greater heel elevation relative to its toes"),
    ("none", "reject", "no suitable measurement, return to visual reasoning"),
)
LETTERS = "ABCDEFGHIJKLMNO"
PROMPT = (
    "You select a measurement for a question about a person. You cannot see the image. "
    "Choose the best measurement for the requested body part and action. "
    "The tools use only projected body joints. They cannot observe objects, depth or timing. "
    "Select no suitable measurement if the key evidence is unavailable. "
    "Do not guess a body side. Return exactly one uppercase letter.\n"
    + "\n".join(letter+". "+row[2] for letter, row in zip(LETTERS, MENU, strict=True))
    + "\nQuestion: "
)


def run(old, root):
    archive(old/"observe", OBS)
    with np.load(old/"observe/bank.npz", allow_pickle=False) as z:
        unique = sorted(set(z["text"].tolist()))
    require(len(unique) == 485 and all(0 < len(t) < 512 and "<|" not in t for t in unique),
            "questions")
    questions = [unique[i] for i in np.random.default_rng(SEED).permutation(len(unique))]
    out = root/"blind"
    out.mkdir()
    dump(out/"questions.json", questions)
    dump(out/"seal.json", dict(questions=digest(out/"questions.json"), source=OBS,
         script=digest(Path(__file__)), protocol=digest(PROTO), n=len(questions)))
    print(len(questions), digest(out/"seal.json"))


def read_questions(folder):
    m = load(folder/"seal.json")
    require(m["questions"] == digest(folder/"questions.json") and m["source"] == OBS and
            m["script"] == digest(Path(__file__)) and m["protocol"] == digest(PROTO), "export")
    q = load(folder/"questions.json")
    require(len(q) == len(set(q)) == m["n"] == 485, "unique questions")
    return q


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "root"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
