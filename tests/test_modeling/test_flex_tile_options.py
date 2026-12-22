import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from specforge.modeling.draft import flex_attention_backend as fab


class FlexTileOptionsTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("SPECFORGE_FLEX_KERNEL_OPTIONS", None)

    def tearDown(self):
        self._env.stop()

    def _props(self, smem):
        return mock.patch.object(
            torch.cuda, "get_device_properties",
            return_value=SimpleNamespace(shared_memory_per_block_optin=smem),
        )

    def test_cpu_and_narrow_heads_keep_defaults(self):
        self.assertEqual(fab.flex_attention_tile_options(256, torch.device("cpu")), {})
        with self._props(99 * 1024):
            self.assertEqual(fab.flex_attention_tile_options(128, torch.device("cuda", 0)), {})

    def test_wide_heads_on_small_smem_get_small_backward_tiles(self):
        with self._props(101376):
            opts = fab.flex_attention_tile_options(256, torch.device("cuda", 0))
        self.assertEqual(opts["bwd_num_stages"], 1)
        self.assertTrue(all(k.startswith("bwd_") for k in opts))

    def test_large_smem_keeps_defaults(self):
        with self._props(227 * 1024):
            self.assertEqual(fab.flex_attention_tile_options(256, torch.device("cuda", 0)), {})

    def test_env_override_wins(self):
        os.environ["SPECFORGE_FLEX_KERNEL_OPTIONS"] = '{"bwd_BLOCK_M1": 16}'
        self.assertEqual(
            fab.flex_attention_tile_options(64, torch.device("cpu")), {"bwd_BLOCK_M1": 16}
        )
        os.environ["SPECFORGE_FLEX_KERNEL_OPTIONS"] = "[1]"
        with self.assertRaises(ValueError):
            fab.flex_attention_tile_options(64, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
