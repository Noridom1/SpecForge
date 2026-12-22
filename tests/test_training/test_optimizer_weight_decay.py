import copy
import unittest

import torch
from pydantic import ValidationError

from specforge.config import Config
from specforge.training.assembly import _optimizer_factory
from tests.test_config.test_schema import MINIMAL


class OptimizerWeightDecayTest(unittest.TestCase):
    def _config(self, **training):
        payload = copy.deepcopy(MINIMAL)
        payload.setdefault("training", {}).update(training)
        return Config.model_validate(payload)

    def test_default_is_zero(self):
        self.assertEqual(self._config().training.weight_decay, 0.0)

    def test_negative_is_rejected(self):
        with self.assertRaises(ValidationError):
            self._config(weight_decay=-0.1)

    def test_factory_passes_weight_decay_to_adamw(self):
        factory = _optimizer_factory(self._config(weight_decay=0.01, max_steps=10))
        optimizer = factory(torch.nn.Linear(2, 2))
        for group in optimizer.optimizer.param_groups:
            self.assertEqual(group["weight_decay"], 0.01)


if __name__ == "__main__":
    unittest.main()
