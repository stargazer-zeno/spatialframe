"""Check adapter namespace identity and frozen switching for online comparison.

Usage: unittest discovery. Synthetic adapters detect accidental inclusion of
other adapters/base weights and verify that switching leaves no trainable tensor.
"""
import unittest
import torch
from mirrorframe.answer_bandit_online import adapter_parameters,switch


class Fake:
    def __init__(self):self.values={n:torch.nn.Parameter(torch.ones(1)) for n in ('layer.lora_A.default.weight','layer.lora_A.rl.weight','layer.lora_A.sft.weight','layer.weight')}
    def named_parameters(self):return self.values.items()
    def parameters(self):return self.values.values()
    def set_adapter(self,name):self.active=name
    def eval(self):self.training=False


class OnlineTests(unittest.TestCase):
    def test_adapter_hash_names_do_not_mix(self):
        model=Fake();p=adapter_parameters(model,'rl');self.assertEqual(list(p),['layer.lora_A.default.weight']);self.assertIs(p['layer.lora_A.default.weight'],model.values['layer.lora_A.rl.weight'])
    def test_switch_freezes_every_parameter(self):
        model=Fake();switch(model,'rl');self.assertEqual(model.active,'rl');self.assertFalse(model.training);self.assertTrue(all(not v.requires_grad for v in model.parameters()))
