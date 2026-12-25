"""Synthetic VISOR coverage tests. Run with PYTHONPATH=scripts; no images or labels."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq12_visor import assess, cluster, crops, levels, select, stats
from mq10_crops import plan


def rect(index, name, x, y, w, h, **metadata):
    metadata.setdefault("class_id", 1)
    return dict(id=index, name=name, segments=[[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],
                **metadata)


def scene():
    return {"annotations":[
        rect("l","left hand",400,500,100,80,class_id=300,in_contact_object="a"),
        rect("r","right hand",1200,500,100,80,class_id=301,
             in_contact_object="hand-not-in-contact"),
        rect("a","cup",350,430,999,30,exhaustive="y")]}


class Coverage(unittest.TestCase):
    def test_p0_equal_windows(self):
        for points in [[[100,360],[220,540]], [[300,250],[900,920]], [[100,80],[700,80]]]:
            batch = [dict(id=k,sha=k,size=[1920,1080],points=points) for k in ("a","b")]
            self.assertEqual([list(b) for b in crops(points)], next(plan(batch))["boxes"])

    def test_shared_unknown_and_ambiguous(self):
        f = scene()
        f["annotations"][1]["in_contact_object"]="a"
        self.assertEqual(select(f)[0],"shared_contact")
        f["annotations"][1]["in_contact_object"]="missing"
        self.assertEqual(select(f)[0],"unknown_contact")
        f = scene()
        f["annotations"].append(rect("extra"," Cup ",1200,300,120,60))
        self.assertEqual(select(f)[3]["duplicate_name"],1)
        self.assertFalse(select(f)[2])

    def test_two_targets_one_incomplete(self):
        f = scene()
        f["annotations"][1]["in_contact_object"]="b"
        f["annotations"].append(rect("b","mug",1210,300,90,60,exhaustive="y"))
        self.assertEqual(len(select(f)[2]),2)
        f["annotations"][-1]["exhaustive"]="n"
        self.assertEqual(len(select(f)[2]),1)
        self.assertEqual(select(f)[3]["not_exhaustive"],1)

    def test_area_and_eccentricity(self):
        _,hands,targets,_ = select(scene())
        row, = assess(hands,targets)
        self.assertIn("strict",levels(row))
        self.assertEqual(row["larger"],0)
        self.assertAlmostEqual(row["central"],0.)
        row["cross"]=True
        self.assertNotIn("clean",levels(row))
        self.assertIn("main",levels(row))
        row["cross"]=False
        row["ecc_close"]=False
        self.assertIn("balanced_area",levels(row))
        self.assertNotIn("strict",levels(row))

    def test_absence_and_clustering(self):
        _,hands,targets,_ = select(scene())
        row, = assess(hands,[(0,rect("a","cup",400,500,50,80))])
        self.assertEqual(levels(row),[])
        self.assertIsNone(row["central"])
        records=[dict(row,person="p",video="v",clip="s",id=i) for i in [0,0,1]]
        self.assertEqual(cluster(records)["double_frames"],1)
        self.assertEqual(cluster(records)["per_clip"],[3])
        self.assertEqual(stats(records)["wins_ties_losses"]["central"],[0,0,0])
