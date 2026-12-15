"""Exercise paper-level numeric, source-axis and anonymous prose checks.

Run with unittest discovery. Mutations affect only temporary copies of generated tables.
"""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PAPER = Path(__file__).resolve().parents[1] / "paper/acl_frameguard_v2"
spec = importlib.util.spec_from_file_location("acl_paper_verify", PAPER / "scripts/verify_acl_paper.py")
audit = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(PAPER / "scripts"))
try:
    spec.loader.exec_module(audit)
finally:
    sys.path.pop(0)


class PaperAuditTests(unittest.TestCase):
    def test_wrong_interval_or_swapped_seed_fails(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            shutil.copytree(PAPER / "tables", folder / "tables")
            for filename, old, new in [
                ("tab3_rl_diagnosis.tex", "+0.33", "+0.34"),
                ("tab3_rl_diagnosis.tex", "Init & 74 & 288", "Init & 288 & 74"),
                ("tab3_rl_diagnosis.tex", "[-0.63, +1.33]", "[-0.63, +1.34]"),
                ("tab5_latency.tex", "161/300", "162/300"),
                ("tab_app_full_4B.tex", "44/41/45", "41/44/45"),
            ]:
                with self.subTest(filename=filename):
                    dest = folder / "tables" / filename
                    original = dest.read_text()
                    self.assertIn(old, original)
                    dest.write_text(original.replace(old, new, 1))
                    with self.assertRaises(ValueError):
                        audit.inspect_metrics(folder)
                    dest.write_text(original)

    def test_unbound_empirical_claims(self):
        for claim in [r"accuracy 71.2\%", "rose by +1.40 pp", "took 1.42 seconds", "accuracy was 63.29",
                      "interval [+0.3, +1.8]", "logs in /root/nas/private"]:
            with self.subTest(claim=claim), self.assertRaises(ValueError):
                audit.prose_check(claim)
        self.assertEqual(audit.prose_check(r"mean \fgWallBalanced{} seconds"), {"WallBalanced"})

    def test_evidence_units(self):
        records, seals = audit.sources()
        self.assertEqual(len(seals), 7)
        self.assertIs(records[5]["evidence_verified"], False)
        self.assertEqual(sum(arm["trials"] for arm in records[6]["arms"].values()), 1200)
        self.assertGreater(audit.inspect_metrics(PAPER)[0], 500)
        self.assertGreaterEqual(audit.bibliography(), 25)
