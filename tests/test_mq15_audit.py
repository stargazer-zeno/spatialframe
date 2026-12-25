"""Synthetic source, timeline and contamination checks for the MQ15 audit.

Use python -B -m unittest discover -s tests -p test_mq15_audit.py -v.
"""
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq15_audit as audit


class AuditTests(unittest.TestCase):
    def test_source_collision_in_reserves(self):
        def build(source,typ):
            return dict(id=source,source=str(source),videoID=f"{source}_123",
                        type=typ,source_hash=audit.token(str(source)))
        pool={k:dict(dev=[build(10*i+j,k) for j in range(2)],
                     hold=[build(10*i+j,k) for j in range(2,5)])
              for i,k in enumerate(audit.TYPES)}
        with patch.object(audit,"SIZE",dict(dev=2,hold=2)):
            self.assertEqual(audit.pools(pool)["source_count"],10)
            pool["abs_dir"]["hold"][-1]=build(0,"abs_dir")
            with self.assertRaisesRegex(ValueError,"source reuse"):
                audit.pools(pool)

    def test_recorded_fallback_only(self):
        pools={k:dict(hold=[dict(id=i*3+j) for j in range(3)]) for i,k in enumerate(audit.TYPES)}
        meta=dict(pools=pools,exclusions=[],selected=[0,2,3,4])
        with patch.object(audit,"SIZE",dict(hold=2)):
            with self.assertRaisesRegex(ValueError,"lock"):
                audit.selection(meta,"hold")
            meta["exclusions"].append(dict(type="rel_dir",id=1,stage="decode"))
            self.assertEqual(len(audit.selection(meta,"hold")),4)

    def test_repeated_frames_not_mistaken_for_cross_split(self):
        source={"a":["one","one","four"],"b":["two","two"],"c":["one"]}
        d=audit.duplicates(source)
        self.assertEqual(d,dict(unique=3,extra_frames=3,within_source_extra=2,
                                between_source_hashes=1,repeated_sources=2))
        self.assertEqual(audit.intersection(source,{"x":["five"]})["shared_hashes"],0)
        overlap=audit.intersection(source,{"a":["six","six"],"c":["seven"]})
        self.assertEqual(overlap,dict(shared_hashes=2,dev=dict(frames=4,sources=2),
                                      hold=dict(frames=3,sources=2)))

    def test_donors(self):
        rows=[dict(donor=i^1) for i in range(4)]
        items=[dict(type=audit.TYPES[i//2],source=str(i)) for i in range(4)]
        self.assertEqual(audit.donor_check(rows,items,2)["reciprocal_pairs"],2)
        items[0]["source"]="1"
        with self.assertRaisesRegex(ValueError,"donor"):
            audit.donor_check(rows,items,2)

    def test_reference_timing(self):
        item=dict(start=2.,end=33.,ref=9.2,fps=25,duration=35.,type="abs_dir")
        times=[dict(time=float(i+2)) for i in range(32)]
        times[7]["time"]=9.212
        ix=[round(i*31/15) for i in range(16)]
        ix[3]=7
        row=dict(question="Between 2.0s and 33.0s, camera at 9.2s",frames=times,indices=ix)
        stats=audit.aggregate([audit.timing(item,row)])
        self.assertEqual(stats["reference_count"],1)
        self.assertEqual(stats["max_absolute_error_ms"]["reference"],12)
        ix[3]=6
        with self.assertRaisesRegex(ValueError,"reference drift"):
            audit.timing(item,row)
        ix[3]=7
        times[8]["time"]+=.2
        with self.assertRaisesRegex(ValueError,"frame drift"):
            audit.timing(item,row)

    def test_media_bytes_and_pixels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            photo=Image.new("RGB",(640,360),"orange")
            def check_file(level):
                path=root/f"{level}.png"
                photo.save(path,compress_level=level)
                entry=dict(path=path.name,sha=sha256(path.read_bytes()).hexdigest())
                return audit.verify_frame((root,entry,"toy"))
            a,b=check_file(0),check_file(7)
            self.assertNotEqual(a[1],b[1])
            self.assertEqual(a[2],b[2])
            with self.assertRaisesRegex(ValueError,"digest"):
                audit.verify_frame((root,dict(path="0.png",sha="bad"),"none"))
            with self.assertRaisesRegex(ValueError,"outside"):
                audit.verify_frame((root,dict(path="../outside.png",sha="bad"),"none"))

    def test_projection_excludes_label(self):
        self.assertEqual(set(audit.COLUMNS),{"question","type","options","videoID"})
