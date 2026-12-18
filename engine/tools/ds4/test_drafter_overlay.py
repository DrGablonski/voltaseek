import unittest

from drafter_overlay import overlay


class TestOverlay(unittest.TestCase):
    def setUp(self):
        self.lines = ["file 0 trunk.gguf", "file 1 xs2.bin", "t mtp.0.attn.x Q8_0 1 0 34 1 32"]
        self.info = {"source_size": 384 * 136, "tensors": []}
        for r in (1, 2, 3):
            for i in range(128):
                name = f"mtp.0.ffn.experts.{i}.w{r}.weight"
                index = len(self.info["tensors"])
                self.lines.append(f"t {name} IQ2_XXS 1 {34+66*index} 66 1 256")
                self.info["tensors"].append([name, "MXFP4", index * 136, 136, [1, 256]])
        self.lines.append("t mtp.1.ffn.experts.0.w1.weight IQ2_XXS 1 25378 66 1 256")

    def build(self):
        return overlay(self.lines, self.info, "../draft.gguf", {0})

    def test_only_selected_experts_change(self):
        lines, delta = self.build()
        self.assertEqual(lines[:2], self.lines[:2])
        self.assertEqual(lines[2], "file 2 ../draft.gguf")
        self.assertEqual(lines[3], self.lines[2])
        self.assertEqual(lines[-1], self.lines[-1])
        self.assertEqual(delta, 384 * (136 - 66))
        self.assertEqual(sum(" MXFP4 2 " in l for l in lines), 384)

    def test_missing_role(self):
        self.info["tensors"].pop()
        with self.assertRaises(ValueError):
            self.build()

    def test_shape(self):
        self.info["tensors"][0][-1] = [256, 1]
        with self.assertRaises(ValueError):
            self.build()

    def test_range(self):
        self.info["source_size"] -= 1
        with self.assertRaises(ValueError):
            self.build()

    def test_stride(self):
        self.info["tensors"][1][2] += 1
        with self.assertRaises(ValueError):
            self.build()

    def test_duplicate(self):
        self.lines.append(self.lines[3])
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
