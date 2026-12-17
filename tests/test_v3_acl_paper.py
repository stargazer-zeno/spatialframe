"""Regression tests for the SymGuard paper's independent score, format and reference checks.

Run with unittest discovery. Mutations use temporary copies and never alter frozen reports.
"""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PAPER=Path(__file__).resolve().parents[1]/'paper/acl_symguard_v3'
sys.path.insert(0,str(PAPER/'scripts'))
from verify_symguard_paper import bib_check, check_layout, format_check, independent, prose


class PaperContract(unittest.TestCase):
    def test_score_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            shutil.copytree(PAPER/'tables',root/'tables')
            self.assertGreater(independent(root),300)
            file=root/'tables/tab1_allocentric.tex'
            text=file.read_text()
            file.write_text(text.replace('66.16','66.61',1))
            with self.assertRaisesRegex(ValueError,'Score mismatch'):
                independent(root)

    def test_empirical_literals_and_disclosure(self):
        for s in [r'Accuracy was \(73.48\%\).','We tested 120 cases.',
                  'The CI was [+1.16, +1.92].','archive /root/nas/example',
                  'Processed by pengxingchen-91']:
            with self.subTest(s=s),self.assertRaises(ValueError):
                prose(s)
        for section in (PAPER/'sections').glob('*.tex'):
            prose(section.read_text())

    def test_acl_and_anonymity(self):
        source=(PAPER/'main.tex').read_text()
        format_check(source)
        for bad in [source.replace('[review]','[final]'),source.replace('Anonymous ACL submission','Research team'),
                    source+r'\onecolumn']:
            with self.assertRaises(ValueError):
                format_check(bad)

    def test_bibliography_keys(self):
        source='\n'.join(f.read_text() for f in (PAPER/'sections').glob('*.tex'))
        self.assertGreater(bib_check(PAPER,source),30)
        with self.assertRaisesRegex(ValueError,'Unknown citation'):
            bib_check(PAPER,source+r'\citep{apc,missingPaper}')

    def test_real_pdf_boundary(self):
        import subprocess
        pages=subprocess.check_output(['pdftotext','-layout',str(PAPER/'main.pdf'),'-'],text=True).rstrip('\f').split('\f')
        aux=r'\newlabel{end:main}{{7}{8}{Conclusion}}'+'\n'+r'\newlabel{sec:limits}{{7}{9}{Limitations}}'
        check_layout(pages,aux)
        misplaced=list(pages)
        misplaced[7],misplaced[8]=misplaced[8],misplaced[7]
        with self.assertRaisesRegex(ValueError,'Eight-page'):
            check_layout(misplaced,aux)
        with self.assertRaisesRegex(ValueError,'Wrong page'):
            check_layout(pages,aux.replace('{7}{8}','{7}{7}'))
