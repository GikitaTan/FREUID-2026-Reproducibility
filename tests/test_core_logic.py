from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.dataset import (
    FREUIDDataset,
    GLOBAL_DEFAULT_TYPE,
    HighresPatchTransform,
    PortraitTextStripTransform,
    RandomSingleDegradation,
    attach_document_type_ids,
    build_transforms,
)
from src.infer import merge_public_metadata
from src.metrics import compute_binary_metrics
from src.model import (
    RegionMILModel,
    _as_feature_map,
    _optional_size,
    _partition_patch_indices,
    aggregate_logits,
    noisy_or_logits,
)
from src.plot_metrics import plotted_metric_values
from src.train import (
    hard_pair_ranking_loss,
    negative_region_auxiliary_loss,
    restore_scheduler_state,
    topk_mean,
)
from src.train_edgedoc import cache_frame, read_noiseprint


class ModelUtilityTests(unittest.TestCase):
    def test_head_residual_dropout_retains_common_evidence(self) -> None:
        model = object.__new__(RegionMILModel)
        torch.nn.Module.__init__(model)
        model.head_residual_dropout_p = 0.5
        model.head_residual_dropout_granularity = "patch"
        model.head_residual_inference_scale = 1.0
        model.train()
        common = torch.full((4, 6), 2.0)
        specialized = torch.full((4, 6), 5.0)

        torch.manual_seed(7)
        expected_mask = torch.rand_like(specialized) < 0.5
        torch.manual_seed(7)
        combined = model._combine_common_and_specialized_logits(
            common,
            specialized,
        )
        self.assertTrue(
            torch.equal(combined, torch.where(expected_mask, common, common + specialized))
        )
        self.assertTrue((combined[expected_mask] == common[expected_mask]).all())

        model.eval()
        self.assertTrue(
            torch.equal(
                model._combine_common_and_specialized_logits(common, specialized),
                common + specialized,
            )
        )

        model.head_residual_inference_scale = 0.25
        self.assertTrue(
            torch.equal(
                model._combine_common_and_specialized_logits(common, specialized),
                common + 0.25 * specialized,
            )
        )

    def test_group_head_residual_dropout_shares_each_semantic_mask(self) -> None:
        model = object.__new__(RegionMILModel)
        torch.nn.Module.__init__(model)
        model.head_residual_dropout_p = 0.5
        model.head_residual_dropout_granularity = "group"
        model.head_residual_inference_scale = 1.0
        model.train()
        common = torch.zeros(64, 4)
        specialized = torch.ones(64, 4)
        combined = model._combine_common_and_specialized_logits(
            common,
            specialized,
        )
        self.assertTrue((combined == combined[:, :1]).all())
        self.assertTrue((combined == 0.0).any())
        self.assertTrue((combined == 1.0).any())

    def test_region_dropout_keeps_evidence_in_each_group(self) -> None:
        model = object.__new__(RegionMILModel)
        torch.nn.Module.__init__(model)
        model.region_dropout_p = 0.999
        model.portrait_indices = (0, 3)
        model.text_indices = (1, 2, 4, 5)
        model.train()
        dropped = model._apply_region_dropout(torch.zeros(16, 6))
        self.assertTrue((dropped[:, model.portrait_indices] == 0).any(dim=1).all())
        self.assertTrue((dropped[:, model.text_indices] == 0).any(dim=1).all())
        model.eval()
        original = torch.randn(2, 6)
        self.assertIs(model._apply_region_dropout(original), original)

    def test_feature_layout_detects_high_resolution_nhwc(self) -> None:
        nhwc = torch.randn(2, 30, 32, 128)
        converted = _as_feature_map(nhwc)
        self.assertEqual(converted.shape, (2, 128, 30, 32))

        nchw = torch.randn(2, 128, 30, 32)
        self.assertIs(_as_feature_map(nchw), nchw)

    def test_noisy_or_matches_probability_definition(self) -> None:
        logits = torch.tensor([[-2.0, 0.5, 1.2], [3.0, -4.0, -1.0]])
        pooled_logits = noisy_or_logits(logits)
        expected = 1.0 - (1.0 - torch.sigmoid(logits)).prod(dim=1)
        self.assertTrue(
            torch.allclose(torch.sigmoid(pooled_logits), expected, atol=1e-6)
        )

    def test_shared_aggregation_and_patch_validation(self) -> None:
        values = torch.tensor([[1.0, 3.0, 2.0]])
        self.assertEqual(aggregate_logits(values, "max", 2).item(), 3.0)
        self.assertEqual(aggregate_logits(values, "topk_mean", 2).item(), 2.5)
        self.assertEqual(_partition_patch_indices(6, (0, 3)), ((0, 3), (1, 2, 4, 5)))
        with self.assertRaises(ValueError):
            _partition_patch_indices(6, (0, 0))
        with self.assertRaises(ValueError):
            _optional_size(0)


class TrainingUtilityTests(unittest.TestCase):
    def test_hard_pair_ranking_prefers_separated_classes(self) -> None:
        targets = torch.tensor([0.0, 0.0, 1.0, 1.0])
        config = {
            "hard_ratio": 1.0,
            "margin": 1.0,
            "temperature": 1.0,
            "weight": 1.0,
        }
        separated = hard_pair_ranking_loss(
            torch.tensor([-3.0, -2.0, 2.0, 3.0]), targets, config
        )
        reversed_loss = hard_pair_ranking_loss(
            torch.tensor([2.0, 3.0, -3.0, -2.0]), targets, config
        )
        self.assertLess(separated.item(), reversed_loss.item())

    def test_negative_region_loss_is_averaged_over_the_whole_batch(self) -> None:
        output = {
            "group_logits": torch.zeros(2, 2),
            "region_logits": torch.zeros(2, 6),
        }
        targets = torch.tensor([0.0, 1.0])
        loss = negative_region_auxiliary_loss(output, targets)
        expected = (3.0 * math.log(2.0)) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_topk_ratio_is_validated(self) -> None:
        values = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(topk_mean(values, 0.5).item(), 3.5)
        with self.assertRaises(ValueError):
            topk_mean(values, 0.0)

    def test_extended_cosine_schedule_uses_the_new_target(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        for _ in range(3):
            optimizer.step()
            scheduler.step()
        state = scheduler.state_dict()

        resumed_optimizer = torch.optim.SGD([parameter], lr=optimizer.param_groups[0]["lr"])
        resumed_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            resumed_optimizer,
            T_max=20,
        )
        restore_scheduler_state(resumed_scheduler, state, target_length=20)
        expected = 0.1 * (1.0 + math.cos(math.pi * 3 / 20)) / 2.0
        self.assertAlmostEqual(resumed_optimizer.param_groups[0]["lr"], expected)
        self.assertEqual(resumed_scheduler.T_max, 20)


class DatasetAndMetricTests(unittest.TestCase):
    def test_same_type_bona_fide_splice_changes_pixels_and_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            colors = {
                "target.png": (255, 0, 0),
                "donor.png": (0, 0, 255),
                "other_type.png": (0, 255, 0),
                "attack.png": (0, 0, 0),
            }
            for name, color in colors.items():
                Image.new("RGB", (100, 60), color).save(root / name)
            frame = pd.DataFrame(
                {
                    "id": ["target", "donor", "other", "attack"],
                    "image_path": list(colors),
                    "type": ["A", "A", "B", "A"],
                    "label": [0, 0, 0, 1],
                }
            )
            dataset = FREUIDDataset(
                frame=frame,
                data_root=root,
                same_type_splice_probability=1.0,
                same_type_splice_area_range=(0.10, 0.25),
            )

            random.seed(123)
            synthetic = dataset[0]
            pixels = np.asarray(synthetic["image"])
            blue_fraction = float(
                np.all(pixels == np.asarray((0, 0, 255)), axis=2).mean()
            )
            self.assertEqual(synthetic["label"].item(), 1.0)
            self.assertGreaterEqual(blue_fraction, 0.09)
            self.assertLessEqual(blue_fraction, 0.26)

            no_same_type_donor = dataset[2]
            self.assertEqual(no_same_type_donor["label"].item(), 0.0)
            self.assertTrue(
                np.all(np.asarray(no_same_type_donor["image"]) == (0, 255, 0))
            )
            original_attack = dataset[3]
            self.assertEqual(original_attack["label"].item(), 1.0)
            self.assertTrue(np.all(np.asarray(original_attack["image"]) == 0))

    def test_public_metadata_requires_complete_unique_ids(self) -> None:
        frame = pd.DataFrame({"id": ["a", "b"], "image_path": ["a.jpeg", "b.jpeg"]})
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "types.csv"
            pd.DataFrame(
                {"id": ["a", "b"], "type": ["BENIN/DL", "EGYPT/DL"]}
            ).to_csv(path, index=False)
            merged = merge_public_metadata(frame, path)
            self.assertEqual(merged["type"].tolist(), ["BENIN/DL", "EGYPT/DL"])

            pd.DataFrame({"id": ["a"], "type": ["BENIN/DL"]}).to_csv(
                path,
                index=False,
            )
            with self.assertRaises(ValueError):
                merge_public_metadata(frame, path)
            merged = merge_public_metadata(frame, path, allow_missing_types=True)
            self.assertEqual(merged["type"].notna().sum(), 1)

    def test_document_type_ids_keep_unknown_rows_at_the_identity_default(self) -> None:
        frame = pd.DataFrame({"type": ["BENIN/DL", "UNKNOWN", None]})
        mapped = attach_document_type_ids(
            frame,
            {"BENIN/DL": 0, GLOBAL_DEFAULT_TYPE: 5},
            default_type_id=5,
        )
        self.assertEqual(mapped["type"].tolist(), ["BENIN/DL", GLOBAL_DEFAULT_TYPE, GLOBAL_DEFAULT_TYPE])
        self.assertEqual(mapped["type_id"].tolist(), [0, 5, 5])

    def test_transform_validation_and_highres_shape(self) -> None:
        with self.assertRaises(ValueError):
            build_transforms(32, training=False, augmentation="unknown")
        with self.assertRaises(ValueError):
            HighresPatchTransform(
                training=False,
                canvas_size=(101, 80),
                patch_grid=(2, 3),
            )
        with self.assertRaises(ValueError):
            RandomSingleDegradation(p=1.5)

        transform = HighresPatchTransform(
            training=False,
            augmentation="none",
            canvas_size=(96, 64),
            patch_grid=(2, 3),
        )
        output = transform(Image.new("RGB", (50, 30), "white"))
        self.assertEqual(output.shape, (6, 3, 32, 32))

    def test_portrait_text_strip_transform_has_e035_geometry(self) -> None:
        transform = PortraitTextStripTransform(
            training=False,
            augmentation="none",
        )
        output = transform(Image.new("RGB", (300, 200), "white"))
        self.assertEqual(output["portrait"].shape, (2, 3, 480, 512))
        self.assertEqual(output["text"].shape, (6, 3, 192, 768))

    def test_perfect_binary_metrics(self) -> None:
        metrics = compute_binary_metrics([0, 0, 1, 1], [-2.0, -1.0, 1.0, 2.0])
        self.assertEqual(metrics["auc"], 1.0)
        self.assertEqual(metrics["audet"], 0.0)
        self.assertEqual(metrics["apcer_at_1pct_bpcer"], 0.0)
        self.assertEqual(metrics["freuid"], 0.0)

    def test_zero_freuid_plot_floor_tracks_the_smallest_positive_value(self) -> None:
        values = plotted_metric_values(
            pd.Series([0.0, 0.1, 0.2]),
            "validation_freuid",
        )
        self.assertEqual(values.iloc[0], 0.05)


class EdgeDocCacheTests(unittest.TestCase):
    def test_existing_noiseprint_is_reused_without_loading_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_dir = root / "images"
            existing_dir = root / "existing"
            cache_dir = root / "cache"
            image_dir.mkdir()
            existing_dir.mkdir()
            Image.new("RGB", (8, 6), (10, 20, 30)).save(image_dir / "sample.jpeg")
            expected_noiseprint = np.arange(48, dtype=np.float32).reshape(6, 8)
            np.save(existing_dir / "sample_noiseprint.npy", expected_noiseprint)

            config = {
                "noiseprint": {
                    "existing_dirs": [str(existing_dir)],
                    "channel": 0,
                    "source_dir": str(root / "missing_source"),
                    "weights": str(root / "missing_weights"),
                },
                "cache": {"compressed": False, "index_flush_every": 1},
            }
            cache_frame(
                pd.DataFrame({"id": ["sample"]}),
                image_dir,
                cache_dir,
                config,
                torch.device("cpu"),
                max_images=None,
                split_name="test",
            )
            with np.load(cache_dir / "sample.npz", allow_pickle=False) as archive:
                cached = archive["input"].astype(np.float32)
            self.assertTrue(np.allclose(cached[1], expected_noiseprint))

    def test_noiseprint_channel_first_and_last(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            chw_path = root / "chw.npy"
            hwc_path = root / "hwc.npy"
            np.save(chw_path, np.stack([np.zeros((5, 6)), np.ones((5, 6))]))
            np.save(hwc_path, np.stack([np.zeros((5, 6)), np.ones((5, 6))], axis=-1))
            self.assertTrue(np.all(read_noiseprint(chw_path, 1) == 1.0))
            self.assertTrue(np.all(read_noiseprint(hwc_path, 1) == 1.0))


if __name__ == "__main__":
    unittest.main()
