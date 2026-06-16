import argparse
import csv
import os
import json
import torch
import tqdm
import mlflow
import safetensors
import transformer_lens
from loguru import logger
from functools import partial
from utils import seed_setup
from data import ActivationsStore
from sae import BatchAbsoluteKSAE, BaseAutoencoder
from metrics import compute_nmse

# Number of sequences to use for Loss Recovered evaluation.
# Using 1 sequence (128 tokens) is very noisy; 4 gives a more stable estimate.
NUM_EVAL_SEQUENCES = 4


def config() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AbsTopK SAE Training Script – trains BatchAbsoluteKSAE "
        "and monitors MSE, nMSE, and Loss Recovered."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="monology/pile-uncopyrighted",
        choices=["Skylion007/openwebtext", "monology/pile-uncopyrighted"],
    )
    parser.add_argument("--log_path", type=str, default="./logs/")
    parser.add_argument("--config_save_path", type=str, default="./configs/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument(
        "--sae_name",
        type=str,
        default="batchabsolutek",
        help="SAE variant name (default: batchabsolutek).",
    )
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--aux_penalty", type=float, default=1 / 32)
    parser.add_argument("--k", type=int, default=51)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--input_unit_norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dictionary_factor", type=int, default=16)
    parser.add_argument("--bandwidth", type=float, default=0.001)
    parser.add_argument("--l1_coeff", type=float, default=0.004)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--num_batches_in_buffer", type=int, default=10)
    parser.add_argument("--num_tokens", type=int, default=int(1e9))
    parser.add_argument("--checkpoint_freq", type=int, default=5000)
    parser.add_argument("--training_steps", type=int, default=30000)
    parser.add_argument(
        "--n_batches_to_dead",
        type=int,
        default=5,
        help="Number of batches to consider a feature dead",
    )
    parser.add_argument(
        "--top_k_aux",
        type=int,
        default=512,
        help="Number of top k activations to use for auxiliary loss",
    )
    parser.add_argument(
        "--perf_log_freq",
        type=int,
        default=1000,
        help="Frequency of performance logging (MSE, nMSE, Loss Recovered)",
    )

    parser.add_argument(
        "--beta1", type=float, default=0.9, help="Beta1 for Adam optimizer"
    )
    parser.add_argument(
        "--beta2", type=float, default=0.99, help="Beta2 for Adam optimizer"
    )
    parser.add_argument("--max_grad_norm", type=float, default=100000)

    parser.add_argument(
        "--model_name",
        type=str,
        default="EleutherAI/pythia-70m",
        choices=[
            "EleutherAI/pythia-70m",
            "google/gemma-2-2b",
            "Qwen/Qwen3-4B",
            "openai-community/gpt2",
            "meta-llama/Llama-3.1-8B",
            "google/gemma-3-12b",
        ],
    )

    args = parser.parse_args()
    return args


def post_init_cfg(args: argparse.Namespace) -> dict:
    cfg = vars(args)
    if cfg["model_name"] == "openai-community/gpt2":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
        cfg["model_name"] = "gpt2"
    elif cfg["model_name"] == "Qwen/Qwen3-4B":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
    elif cfg["model_name"] == "google/gemma-2-2b":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
    elif cfg["model_name"] == "EleutherAI/pythia-70m":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
    elif cfg["model_name"] == "meta-llama/Llama-3.1-8B":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
    elif cfg["model_name"] == "google/gemma-3-12b":
        cfg["hook_point"] = f"blocks.{cfg['layer']}.hook_resid_post"
    else:
        raise ValueError(f"Invalid model name: {cfg['model_name']}")

    cfg["name"] = (
        f"{cfg['model_name'].split('/')[-1]}_{cfg['dataset'].split('/')[-1]}"
        f"_{cfg['hook_point']}_{cfg['dictionary_factor']}"
        f"_{cfg['sae_name']}_{cfg['k']}_{cfg['lr']}"
    )
    logger.info(f"Post-initializing configuration: {cfg}")
    logger.info(f"Generated hook point: {cfg['hook_point']}")
    return cfg


def reconstr_hook(activation, hook, sae_out):
    return sae_out


def zero_abl_hook(activation, hook):
    return torch.zeros_like(activation)


@torch.no_grad()
def compute_loss_recovered(
    model: transformer_lens.HookedTransformer,
    sae: BatchAbsoluteKSAE,
    activations_store: ActivationsStore,
    cfg: dict,
    num_sequences: int = NUM_EVAL_SEQUENCES,
) -> dict:
    model.eval()

    batch_tokens = activations_store.get_batch_tokens()[:num_sequences]
    batch = activations_store.get_activations(batch_tokens).reshape(
        -1, sae.cfg["act_size"]
    )

    # Save and restore dead-feature counter to avoid side effects.
    saved_num_not_active = sae.num_batches_not_active.clone()

    sae_output = sae(batch)["sae_out"].reshape(
        batch_tokens.shape[0], batch_tokens.shape[1], -1
    )

    sae.num_batches_not_active.copy_(saved_num_not_active)

    h_orig = model(batch_tokens, return_type="loss").item()
    h_star = model.run_with_hooks(
        batch_tokens,
        fwd_hooks=[(sae.cfg["hook_point"], partial(reconstr_hook, sae_out=sae_output))],
        return_type="loss",
    ).item()
    h_zero = model.run_with_hooks(
        batch_tokens,
        fwd_hooks=[(sae.cfg["hook_point"], zero_abl_hook)],
        return_type="loss",
    ).item()

    loss_recovered = (h_star - h_zero) / (h_orig - h_zero + 1e-10)
    ce_degradation = h_orig - h_star

    return {
        "h_orig": h_orig,
        "h_star": h_star,
        "h_zero": h_zero,
        "loss_recovered": loss_recovered,
        "ce_degradation": ce_degradation,
    }


def _to_float(val) -> float:
    if isinstance(val, torch.Tensor):
        return val.item()
    return float(val)


CSV_HEADER = [
    "step",
    "loss",
    "l2_loss",
    "l1_loss",
    "l0_norm",
    "l1_norm",
    "aux_loss",
    "num_dead_features",
    "positive_features",
    "negative_features",
    "nmse",
    "h_orig",
    "h_star",
    "h_zero",
    "loss_recovered",
    "ce_degradation",
]


def init_csv_logger(csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)


def log_to_csv(csv_path: str, row: dict) -> None:
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([row.get(h, "") for h in CSV_HEADER])


def save_checkpoint(sae: BaseAutoencoder, cfg: dict, idx: int) -> None:
    save_dir = f"checkpoints/{cfg['name']}"
    os.makedirs(save_dir, exist_ok=True)

    sae_path = os.path.join(save_dir, f"sae_{idx}.safetensors")
    safetensors.torch.save_file(sae.state_dict(), sae_path)
    logger.info(f"Model saved as {sae_path}")

    json_safe_cfg = {}
    for key, value in cfg.items():
        if isinstance(value, (int, float, str, bool, type(None))):
            json_safe_cfg[key] = value
        elif isinstance(value, (torch.dtype, type)):
            json_safe_cfg[key] = str(value)
        else:
            json_safe_cfg[key] = str(value)

    config_path = os.path.join(save_dir, f"config_{idx}.json")
    with open(config_path, "w") as f:
        json.dump(json_safe_cfg, f, indent=4)
    logger.info(f"Config saved as {config_path}")


def train_abstopk() -> None:
    args = config()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.error("CUDA is not available")
        raise ValueError("CUDA is not available")
    else:
        logger.info(f"Using device: {device}")

    seed_setup(args.seed)

    torch_dtype = getattr(torch, args.torch_dtype)
    cfg = post_init_cfg(args)

    model = (
        transformer_lens.HookedTransformer.from_pretrained(cfg["model_name"])
        .to(torch_dtype)
        .to(cfg["device"])
    )

    cfg["act_size"] = model.cfg.d_model
    cfg["dict_size"] = cfg["dictionary_factor"] * cfg["act_size"]
    cfg["dtype"] = torch_dtype
    activations_store = ActivationsStore(model, cfg)

    sae = BatchAbsoluteKSAE(cfg)

    csv_dir = os.path.join("logs", "abstopk_metrics")
    model_tag = cfg["model_name"].split("/")[-1]
    csv_path = os.path.join(
        csv_dir,
        f"{model_tag}_layer{cfg['layer']}_k{cfg['k']}_abstopk.csv",
    )
    init_csv_logger(csv_path)
    logger.info(f"CSV metrics will be saved to {csv_path}")

    train_sae(sae, activations_store, model, cfg, csv_path)

    print_training_summary(cfg, csv_path)


def train_sae(
    sae: BatchAbsoluteKSAE,
    activations_store: ActivationsStore,
    model: transformer_lens.HookedTransformer,
    cfg: dict,
    csv_path: str,
) -> None:
    optimizer = torch.optim.Adam(
        sae.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"])
    )
    training_steps = cfg["training_steps"]
    pbar = tqdm.tqdm(range(training_steps))

    mlflow.set_experiment(cfg["name"])
    mlflow.pytorch.autolog()
    mlflow.log_params(cfg)

    for idx in pbar:
        batch = activations_store.next_batch()
        sae_output = sae(batch)

        mse_loss = _to_float(sae_output["l2_loss"])
        nmse_val = compute_nmse(batch, sae_output["sae_out"])

        base_row = {
            "step": idx,
            "loss": _to_float(sae_output["loss"]),
            "l2_loss": mse_loss,
            "l1_loss": _to_float(sae_output["l1_loss"]),
            "l0_norm": _to_float(sae_output["l0_norm"]),
            "l1_norm": _to_float(sae_output["l1_norm"]),
            "aux_loss": _to_float(sae_output["aux_loss"]),
            "num_dead_features": _to_float(sae_output["num_dead_features"]),
            "positive_features": _to_float(sae_output["positive_features"]),
            "negative_features": _to_float(sae_output["negative_features"]),
            "nmse": nmse_val,
        }

        mlflow.log_metrics(
            {
                "loss": base_row["loss"],
                "l0_norm": base_row["l0_norm"],
                "l2_loss": base_row["l2_loss"],
                "l1_loss": base_row["l1_loss"],
                "l1_norm": base_row["l1_norm"],
                "num_dead_features": base_row["num_dead_features"],
                "positive_features": base_row["positive_features"],
                "negative_features": base_row["negative_features"],
                "nmse": nmse_val,
            },
            step=idx,
        )

        if idx % cfg["perf_log_freq"] == 0:
            perf = compute_loss_recovered(model, sae, activations_store, cfg)
            mlflow.log_metrics(
                {
                    "performance/loss_recovered": perf["loss_recovered"],
                    "performance/ce_degradation": perf["ce_degradation"],
                    "performance/h_orig": perf["h_orig"],
                    "performance/h_star": perf["h_star"],
                    "performance/h_zero": perf["h_zero"],
                },
                step=idx,
            )
            logger.info(
                f"Step {idx} | Loss Recovered: {perf['loss_recovered']:.4f} | "
                f"nMSE: {nmse_val:.6f} | MSE: {mse_loss:.6f}"
            )
            base_row.update(perf)

        log_to_csv(csv_path, base_row)

        if idx % cfg["checkpoint_freq"] == 0 and idx > 0:
            save_checkpoint(sae, cfg, idx)

        loss = sae_output["loss"]
        pbar.set_postfix(
            {
                "Loss": f"{loss.item():.4f}",
                "L0": f"{sae_output['l0_norm']:.1f}",
                "nMSE": f"{nmse_val:.4f}",
            }
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg["max_grad_norm"])
        sae.make_decoder_weights_and_grad_unit_norm()
        optimizer.step()
        optimizer.zero_grad()

    save_checkpoint(sae, cfg, training_steps)


def print_training_summary(cfg: dict, csv_path: str) -> None:
    logger.info("=" * 60)
    logger.info("AbsTopK SAE Training Summary")
    logger.info("=" * 60)
    logger.info(f"Model:        {cfg['model_name']}")
    logger.info(f"Layer:        {cfg['layer']}")
    logger.info(f"Hook point:   {cfg['hook_point']}")
    logger.info(f"k:            {cfg['k']}")
    logger.info(f"Dict size:    {cfg['dict_size']}")
    logger.info(f"Steps:        {cfg['training_steps']}")
    logger.info(f"CSV metrics:  {csv_path}")

    try:
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if rows:
                last = rows[-1]
                logger.info("-" * 60)
                logger.info("Final metrics (last logged step):")
                logger.info(f"  Step:              {last.get('step', 'N/A')}")
                logger.info(f"  MSE Loss:          {last.get('l2_loss', 'N/A')}")
                logger.info(f"  nMSE:              {last.get('nmse', 'N/A')}")
                logger.info(f"  L0 Norm:           {last.get('l0_norm', 'N/A')}")
                logger.info(f"  Loss Recovered:    {last.get('loss_recovered', 'N/A')}")
                logger.info(f"  CE Degradation:    {last.get('ce_degradation', 'N/A')}")
                logger.info(f"  Positive features: {last.get('positive_features', 'N/A')}")
                logger.info(f"  Negative features: {last.get('negative_features', 'N/A')}")
    except Exception as e:
        logger.warning(f"Could not read CSV summary: {e}")

    logger.info("=" * 60)


if __name__ == "__main__":
    train_abstopk()
