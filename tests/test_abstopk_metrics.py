import sys
import os
import csv
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics import compute_nmse
from train_abstopk import (
    init_csv_logger,
    log_to_csv,
    CSV_HEADER,
    _to_float,
)


class TestComputeNMSE:
    def test_zero_error(self):
        x = torch.randn(32, 128)
        assert compute_nmse(x, x) == pytest.approx(0.0, abs=1e-8)

    def test_known_error(self):
        x = torch.ones(1, 4)
        x_hat = torch.zeros(1, 4)
        # ||x-x_hat||^2 = 4, ||x||^2 = 4, nMSE = 1.0
        assert compute_nmse(x, x_hat) == pytest.approx(1.0, abs=1e-6)

    def test_per_sample_averaging(self):
        x = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        x_hat = torch.tensor([[0.5, 0.0], [0.0, 0.0]])
        # sample 0: ||x-x_hat||^2=0.25, ||x||^2=1.0, nMSE=0.25
        # sample 1: ||x-x_hat||^2=1.0, ||x||^2=1.0, nMSE=1.0
        # average = (0.25 + 1.0) / 2 = 0.625
        assert compute_nmse(x, x_hat) == pytest.approx(0.625, abs=1e-5)

    def test_batch_dimension(self):
        x = torch.randn(64, 256)
        x_hat = x + torch.randn(64, 256) * 0.01
        result = compute_nmse(x, x_hat)
        assert 0.0 <= result < 1.0

    def test_returns_python_float(self):
        x = torch.randn(4, 8)
        x_hat = torch.randn(4, 8)
        result = compute_nmse(x, x_hat)
        assert isinstance(result, float)


class TestCSVLogger:
    def test_init_creates_file_with_header(self, tmp_path):
        csv_path = str(tmp_path / "test_metrics.csv")
        init_csv_logger(csv_path)
        assert os.path.exists(csv_path)
        with open(csv_path) as f:
            reader = csv.reader(f)
            header = next(reader)
        assert header == CSV_HEADER

    def test_log_writes_row(self, tmp_path):
        csv_path = str(tmp_path / "test_metrics.csv")
        init_csv_logger(csv_path)
        row = {"step": 0, "loss": 1.5, "l2_loss": 0.5, "nmse": 0.1}
        log_to_csv(csv_path, row)
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["step"] == "0"
        assert rows[0]["loss"] == "1.5"

    def test_missing_fields_default_to_empty(self, tmp_path):
        csv_path = str(tmp_path / "test_metrics.csv")
        init_csv_logger(csv_path)
        row = {"step": 0, "loss": 1.0}
        log_to_csv(csv_path, row)
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert rows[0]["h_orig"] == ""

    def test_multiple_rows(self, tmp_path):
        csv_path = str(tmp_path / "test_metrics.csv")
        init_csv_logger(csv_path)
        for i in range(5):
            log_to_csv(csv_path, {"step": i, "loss": float(i)})
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 5


class TestToFloat:
    def test_tensor_to_float(self):
        t = torch.tensor(3.14)
        result = _to_float(t)
        assert isinstance(result, float)
        assert result == pytest.approx(3.14, abs=1e-4)

    def test_python_float_passthrough(self):
        result = _to_float(2.718)
        assert isinstance(result, float)
        assert result == pytest.approx(2.718, abs=1e-4)

    def test_int_to_float(self):
        result = _to_float(42)
        assert isinstance(result, float)
        assert result == 42.0


class TestPostInitCfg:
    def test_gpt2_model_name_remapping(self):
        import argparse
        from train_abstopk import post_init_cfg

        args = argparse.Namespace(
            dataset="monology/pile-uncopyrighted",
            log_path="./logs/",
            config_save_path="./configs/",
            seed=42,
            device="cpu",
            verbose=True,
            sae_name="batchabsolutek",
            layer=6,
            torch_dtype="float32",
            batch_size=128,
            aux_penalty=1 / 32,
            k=76,
            lr=3e-4,
            input_unit_norm=False,
            dictionary_factor=16,
            bandwidth=0.001,
            l1_coeff=0.004,
            seq_len=128,
            num_batches_in_buffer=10,
            num_tokens=int(1e9),
            checkpoint_freq=5000,
            training_steps=1000,
            n_batches_to_dead=5,
            top_k_aux=512,
            perf_log_freq=100,
            beta1=0.9,
            beta2=0.99,
            max_grad_norm=100000,
            model_name="openai-community/gpt2",
        )
        cfg = post_init_cfg(args)
        assert cfg["model_name"] == "gpt2"
        assert cfg["hook_point"] == "blocks.6.hook_resid_post"

    def test_pythia_hook_point(self):
        import argparse
        from train_abstopk import post_init_cfg

        args = argparse.Namespace(
            dataset="monology/pile-uncopyrighted",
            log_path="./logs/",
            config_save_path="./configs/",
            seed=42,
            device="cpu",
            verbose=True,
            sae_name="batchabsolutek",
            layer=3,
            torch_dtype="float32",
            batch_size=128,
            aux_penalty=1 / 32,
            k=51,
            lr=3e-4,
            input_unit_norm=False,
            dictionary_factor=16,
            bandwidth=0.001,
            l1_coeff=0.004,
            seq_len=128,
            num_batches_in_buffer=10,
            num_tokens=int(1e9),
            checkpoint_freq=5000,
            training_steps=1000,
            n_batches_to_dead=5,
            top_k_aux=512,
            perf_log_freq=100,
            beta1=0.9,
            beta2=0.99,
            max_grad_norm=100000,
            model_name="EleutherAI/pythia-70m",
        )
        cfg = post_init_cfg(args)
        assert cfg["hook_point"] == "blocks.3.hook_resid_post"
        assert "pythia-70m" in cfg["name"]

    def test_llama_hook_point(self):
        import argparse
        from train_abstopk import post_init_cfg

        args = argparse.Namespace(
            dataset="monology/pile-uncopyrighted",
            log_path="./logs/",
            config_save_path="./configs/",
            seed=42,
            device="cpu",
            verbose=True,
            sae_name="batchabsolutek",
            layer=24,
            torch_dtype="float32",
            batch_size=128,
            aux_penalty=1 / 32,
            k=128,
            lr=3e-4,
            input_unit_norm=False,
            dictionary_factor=16,
            bandwidth=0.001,
            l1_coeff=0.004,
            seq_len=128,
            num_batches_in_buffer=10,
            num_tokens=int(1e9),
            checkpoint_freq=5000,
            training_steps=1000,
            n_batches_to_dead=5,
            top_k_aux=512,
            perf_log_freq=100,
            beta1=0.9,
            beta2=0.99,
            max_grad_norm=100000,
            model_name="meta-llama/Llama-3.1-8B",
        )
        cfg = post_init_cfg(args)
        assert cfg["hook_point"] == "blocks.24.hook_resid_post"
        assert "Llama-3.1-8B" in cfg["name"]

    def test_gemma3_hook_point(self):
        import argparse
        from train_abstopk import post_init_cfg

        args = argparse.Namespace(
            dataset="monology/pile-uncopyrighted",
            log_path="./logs/",
            config_save_path="./configs/",
            seed=42,
            device="cpu",
            verbose=True,
            sae_name="batchabsolutek",
            layer=6,
            torch_dtype="float32",
            batch_size=128,
            aux_penalty=1 / 32,
            k=230,
            lr=3e-4,
            input_unit_norm=False,
            dictionary_factor=16,
            bandwidth=0.001,
            l1_coeff=0.004,
            seq_len=128,
            num_batches_in_buffer=10,
            num_tokens=int(1e9),
            checkpoint_freq=5000,
            training_steps=1000,
            n_batches_to_dead=5,
            top_k_aux=512,
            perf_log_freq=100,
            beta1=0.9,
            beta2=0.99,
            max_grad_norm=100000,
            model_name="google/gemma-3-12b",
        )
        cfg = post_init_cfg(args)
        assert cfg["hook_point"] == "blocks.6.hook_resid_post"
        assert "gemma-3-12b" in cfg["name"]
