"""Test lazy on-demand tool initialization, actual argument isolation and failure.

Usage: unittest discovery. Injected fake backends only test runtime plumbing;
all generated test files are temporary and never become experiment evidence.
"""
import tempfile
from pathlib import Path
import unittest
from PIL import Image
from mirrorframe.trajectory_live import LiveLocator
from mirrorframe.trajectory_policy import evaluate_one


class DirectPolicy:
    def generate(self,history,budget):
        return dict(text='{"action":"answer","semantic_answer":"left"}',generated_tokens=12,
                    input_tokens=100,visual_tokens=64,elapsed_seconds=.1)


class LiveTrajectoryTests(unittest.TestCase):
    def test_direct_answer_does_not_initialize_or_call_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'private_filename.png';Image.new('RGB',(16,16)).save(image)
            def forbidden(*args):raise AssertionError('unrequested backend initialization')
            provider=LiveLocator(image,'current question',root,'g','p',factory=forbidden)
            result=evaluate_one(DirectPolicy(),dict(image=str(image),question='current question'),'DYNAMIC',provider)
            self.assertEqual(result['tool_invocations'],0);self.assertEqual(provider.invocations,0)
            self.assertFalse((root/'actual_tool.json').exists())

    def test_current_pixels_question_only_and_one_call_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'private_filename.png';Image.new('RGB',(16,16)).save(image)
            seen=[]
            def factory(*paths):
                def backend(pixels,question):
                    seen.append((pixels.size,getattr(pixels,'filename',None),question))
                    return dict(status='unavailable',observations={},calls=[],tool_calls=1,elapsed_seconds=.2,is_gold=False)
                return backend
            provider=LiveLocator(image,'only this question',root,'g','p',factory=factory)
            result=provider()
            self.assertEqual(seen,[((16,16),None,'only this question')])
            self.assertEqual(result['status'],'unavailable');self.assertEqual(result['observations'],{})
            self.assertTrue((root/'actual_tool.json').exists())
            with self.assertRaisesRegex(ValueError,'budget'):provider()

    def test_backend_initialization_failure_is_explicit_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'image.png';Image.new('RGB',(16,16)).save(image)
            def failed(*paths):raise RuntimeError('backend missing')
            result=LiveLocator(image,'question',root,'g','p',factory=failed)()
            self.assertEqual(result['status'],'unavailable');self.assertEqual(result['observations'],{})
            self.assertEqual(result['tool_calls'],0);self.assertIn('backend missing',result['error'])
            self.assertGreaterEqual(result['backend_load_seconds'],0)
