"""Execute unchanged expansion proposals against the new frozen blind packet.

Usage: PYTHONPATH=src conda run -n spatialframe python
scripts/annotation/preannotate_visual_prep.py --packet PATH --out NEW_RUN.
Reuses the historical runner without editing it; outputs actual DINO/RTMW raw
proposals. No acceptance, labels, answer model or training is performed here.
"""
import importlib.util
from pathlib import Path

if __name__=='__main__':
    path=Path(__file__).with_name('preannotate_expansion.py')
    spec=importlib.util.spec_from_file_location('existing_preannotation',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.main()
