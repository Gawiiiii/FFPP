"""CPU smoke/regression checks; no pretrained models or datasets are downloaded."""

import gc
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from dataset import ImageDataset
from losses.student_wdp_losses import total_student_loss
from models.student_wdp import WDPStudent
from train_student_wdp import TeacherCacheDataset, build_student
from generate_student_outputs import load_student_from_checkpoint


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(10)

    def test_predictor_gradients_and_checkpoint_roundtrip(self):
        # Small spatial/text inputs exercise real student branches on CPU.
        model = WDPStudent(d_fr=512, cond_dim=512, num_tokens=5, text_dim=12)
        z = torch.randn(1, 4, 8, 8)
        phi = torch.randn(1, 3, 5, 12)
        source_fr = torch.randn(1, 512)
        target_fr = torch.randn(1, 512)
        timesteps = torch.tensor([101, 51, 1])
        inputs = (z, phi, source_fr, target_fr, timesteps)
        output = model(*inputs, num_refine_steps=2)
        self.assertEqual(output["z_student"].shape, z.shape)
        self.assertEqual(output["phi_student"].shape, phi.shape)
        # Residual heads start at zero, so the untrained student is an identity.
        torch.testing.assert_close(output["z_student"], z)
        torch.testing.assert_close(output["phi_student"], phi)
        batch = {"z_inv": z, "z_teacher": z + 0.02 * torch.randn_like(z),
                 "phi_base": phi, "phi_teacher": phi + 0.02 * torch.randn_like(phi)}
        loss, _ = total_student_loss(output, batch, {"z": 1, "phi": 1, "refiner": 1})
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in (model.latent_adapter.out_conv.weight,
                          model.null_text_predictor.coeff_mlp[-1].weight,
                          model.refiner.out_conv.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = model(*inputs, num_refine_steps=2)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "student.pt"
            torch.save({"student": model.state_dict()}, checkpoint)
            loaded = load_student_from_checkpoint(
                checkpoint, "E", None, "cpu", text_dim=12, num_tokens=5,
            )
            with torch.no_grad():
                actual = loaded(*inputs, num_refine_steps=2)
            torch.testing.assert_close(actual["z_student"], expected["z_student"])
            torch.testing.assert_close(actual["phi_student"], expected["phi_student"])
        del optimizer, model, loaded
        gc.collect()

    def test_cache_loading_preserves_text_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = {"z_inv": torch.zeros(4, 8, 8), "phi_base": torch.zeros(3, 5, 12),
                      "source_fr": torch.zeros(512), "target_fr": torch.zeros(512)}
            torch.save(sample, Path(directory) / "sample.pt")
            loaded = TeacherCacheDataset(directory)[0]
            student = build_student(SimpleNamespace(version="B"), loaded)
            self.assertEqual(loaded["z_inv"].shape, (1, 4, 8, 8))
            self.assertEqual(student.null_text_predictor.basis.shape, (16, 5, 12))

    def test_module_ablations_preserve_disabled_controls(self):
        model = WDPStudent(d_fr=8, cond_dim=16, num_tokens=5, text_dim=12)
        # Set nonzero residual heads, so disabled-branch assertions are meaningful.
        for module in (model.latent_adapter.out_conv,
                       model.null_text_predictor.coeff_mlp[-1], model.refiner.out_conv):
            torch.nn.init.constant_(module.bias, 0.1)
        z = torch.randn(1, 4, 8, 8)
        phi = torch.randn(1, 3, 5, 12)
        inputs = (z, phi, torch.randn(1, 8), torch.randn(1, 8), [101, 51, 1])
        with torch.no_grad():
            full = model(*inputs, num_refine_steps=2)
            no_latent = model(*inputs, num_refine_steps=2, ablation_mode="no_latent_adapter_refiner")
            no_phi = model(*inputs, num_refine_steps=2, ablation_mode="no_nulltext_embedding_adapter")
        self.assertFalse(torch.equal(full["z_student"], z))
        self.assertFalse(torch.equal(full["phi_student"], phi))
        torch.testing.assert_close(no_latent["z_student"], z)
        torch.testing.assert_close(no_phi["phi_student"], phi)


class InputTests(unittest.TestCase):
    def test_dotted_stems_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            Image.new("RGB", (8, 8)).save(Path(directory) / "person.01.PNG")
            dataset = ImageDataset(directory)
            self.assertEqual(dataset[0][0], "person.01")

    def test_duplicate_stems_cannot_overwrite_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            Image.new("RGB", (8, 8)).save(Path(directory) / "person.jpg")
            Image.new("RGB", (8, 8)).save(Path(directory) / "person.png")
            with self.assertRaisesRegex(ValueError, "Duplicate image stem"):
                ImageDataset(directory)


if __name__ == "__main__":
    unittest.main()
