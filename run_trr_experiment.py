"""Transmission-residual restoration on a frozen E-URM checkpoint.

The published E-URM weights stay fixed. This script trains a small head that
reads the raw image and the E-URM output, predicts backscatter and transmission,
and adds a gated residual. Real UIEB pairs and two synthetic depths are used
for training. Held-out depths, the locked UIEB test split, Challenge-60, and a
fixed 60-image EUVP-dark sample are used only for evaluation.
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(
    os.path.dirname(HERE),
    "Underwater-Image-Enhanncement-and-Restoration-main",
)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "paper_records"))

from dataset_catalog import EUVP_RAW, UIEB_CHALLENGE, list_images  # noqa: E402
from improved_underwater_restoration import (  # noqa: E402
    build_paper_variant,
    create_improved_transforms,
    set_reproducibility_seed,
)
from quality_metrics import denormalize, psnr_per_image, ssim_per_image, uciqe_image, uiqm_image  # noqa: E402
from train_uieb_reference import find_reference, read_rgb  # noqa: E402

CACHE = os.path.join(HERE, "cache")
RUN = os.path.join(HERE, "runs")
FIG = os.path.join(HERE, "figures")
CKPT = os.path.join(ROOT, "zenodo_deposit", "e-urm_epoch29_best_val_psnr.pt")
RAW_DIR = os.path.join(ROOT, "archive", "UIEB")

SEED = 2026
EPOCHS = 8
BATCH = 8
LR = 1e-3
DEPTHS_TRAIN = (0.4, 0.8)
DEPTHS_TEST = (0.2, 0.4, 0.6, 0.8, 1.0)
RATES = np.array([2.0, 1.5, 0.8], dtype=np.float32)
VEIL = np.array([0.35, 0.62, 0.72], dtype=np.float32)
LOSS_W = {"l1": 0.45, "sobel": 0.15, "cycle": 0.30, "cast": 0.10}


def read_ids(split):
    path = os.path.join(ROOT, "paper_records", f"uieb_{split}.txt")
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def to_norm(batch_uint_or_float):
    tensor = torch.from_numpy(np.ascontiguousarray(batch_uint_or_float))
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.permute(0, 3, 1, 2).float()
    if tensor.max() > 1.5:
        tensor = tensor / 255.0
    return tensor


def load_eurm(device):
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = build_paper_variant("e-urm")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, int(checkpoint["epoch"])


def resize_pair(raw_rgb, reference_rgb, transform):
    augmented = transform(image=reference_rgb, degraded=raw_rgb)
    raw = denormalize(augmented["degraded"].unsqueeze(0))[0].permute(1, 2, 0).numpy()
    reference = denormalize(augmented["image"].unsqueeze(0))[0].permute(1, 2, 0).numpy()
    return raw.astype(np.float32), reference.astype(np.float32)


def degrade_reference(reference01, depth):
    transmission = np.exp(-float(depth) * RATES).reshape(1, 1, 3)
    veil = VEIL.reshape(1, 1, 3)
    formed = reference01 * transmission + veil * (1.0 - transmission)
    return np.clip(formed, 0.0, 1.0).astype(np.float32)


def run_eurm_numpy(model, images01, device):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images01), 4):
            batch = np.stack(images01[start:start + 4])
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device)
            tensor = tensor * 2.0 - 1.0
            restored = denormalize(model(tensor)).permute(0, 2, 3, 1).cpu().numpy()
            outputs.append(restored.astype(np.float32))
    return np.concatenate(outputs, axis=0)


def cache_training_arrays(model, transform, device):
    os.makedirs(CACHE, exist_ok=True)
    marker = os.path.join(CACHE, "cache_meta.json")
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("complete"):
            print("Cache already complete", flush=True)
            return
    train_ids = read_ids("train")
    valid_ids = read_ids("validation")
    started = time.time()
    print(f"Caching {len(train_ids)} train and {len(valid_ids)} validation images", flush=True)

    def collect(ids, synthetic):
        raws, refs, eurms = [], [], []
        synthetic_bank = {depth: [] for depth in DEPTHS_TRAIN}
        eurm_bank = {depth: [] for depth in DEPTHS_TRAIN}
        for index, image_id in enumerate(ids):
            raw_rgb = read_rgb(os.path.join(RAW_DIR, image_id))
            ref_rgb = read_rgb(find_reference(image_id))
            raw01, ref01 = resize_pair(raw_rgb, ref_rgb, transform)
            raws.append(raw01)
            refs.append(ref01)
            if synthetic:
                for depth in DEPTHS_TRAIN:
                    synthetic_bank[depth].append(degrade_reference(ref01, depth))
            if (index + 1) % 100 == 0:
                print(f"  resized {index + 1}/{len(ids)}", flush=True)
        print(f"  E-URM on {len(raws)} real images", flush=True)
        eurms = run_eurm_numpy(model, raws, device)
        if synthetic:
            for depth in DEPTHS_TRAIN:
                print(f"  E-URM on depth {depth}", flush=True)
                eurm_bank[depth] = run_eurm_numpy(model, synthetic_bank[depth], device)
        def as_uint8(array):
            return np.clip(np.round(np.asarray(array) * 255.0), 0, 255).astype(np.uint8)

        payload = {
            "raw": as_uint8(np.stack(raws)),
            "reference": as_uint8(np.stack(refs)),
            "eurm": as_uint8(eurms),
        }
        if synthetic:
            for depth in DEPTHS_TRAIN:
                tag = f"{depth:.1f}"
                payload[f"syn_{tag}"] = as_uint8(np.stack(synthetic_bank[depth]))
                payload[f"eurm_{tag}"] = as_uint8(eurm_bank[depth])
        return payload

    train_payload = collect(train_ids, True)
    np.savez_compressed(os.path.join(CACHE, "train.npz"), **train_payload)
    valid_payload = collect(valid_ids, False)
    np.savez_compressed(os.path.join(CACHE, "valid.npz"), **valid_payload)
    meta = {
        "complete": True,
        "train_ids": train_ids,
        "valid_ids": valid_ids,
        "seconds": round(time.time() - started, 1),
        "depths_train": list(DEPTHS_TRAIN),
        "rates_rgb": RATES.tolist(),
        "veil_rgb": VEIL.tolist(),
        "dtype": "uint8",
    }
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(f"Cache saved in {meta['seconds']} s", flush=True)


class HeadSamples(Dataset):
    def __init__(self, path):
        archive = np.load(path)
        raw = [archive["raw"]]
        eurm = [archive["eurm"]]
        reference = [archive["reference"]]
        for depth in DEPTHS_TRAIN:
            tag = f"{depth:.1f}"
            raw.append(archive[f"syn_{tag}"])
            eurm.append(archive[f"eurm_{tag}"])
            reference.append(archive["reference"])
        self.raw = np.concatenate(raw, axis=0)
        self.eurm = np.concatenate(eurm, axis=0)
        self.reference = np.concatenate(reference, axis=0)

    def __len__(self):
        return int(self.raw.shape[0])

    def __getitem__(self, index):
        def unit(array):
            return torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)

        return unit(self.raw[index]), unit(self.eurm[index]), unit(self.reference[index])


class TransmissionResidualHead(nn.Module):
    def __init__(self, use_gate):
        super().__init__()
        self.use_gate = use_gate
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.backscatter = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, 3, kernel_size=1))
        self.transmission = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
        )
        self.residual = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, raw01, enhanced01):
        features = self.encoder(torch.cat([raw01, enhanced01], dim=1))
        backscatter = torch.sigmoid(self.backscatter(features))
        transmission = torch.sigmoid(self.transmission(features))
        transmission = 0.05 + 0.93 * transmission
        residual = torch.tanh(self.residual(features))
        size = raw01.shape[-2:]
        if transmission.shape[-2:] != size:
            transmission = F.interpolate(transmission, size=size, mode="bilinear", align_corners=False)
            residual = F.interpolate(residual, size=size, mode="bilinear", align_corners=False)
        if self.use_gate:
            gate = torch.sigmoid(F.softplus(self.beta) * (1.0 - transmission))
        else:
            gate = torch.ones_like(transmission)
        restored = torch.clamp(enhanced01 + gate * residual, 0.0, 1.0)
        reformed = restored * transmission + backscatter * (1.0 - transmission)
        return restored, reformed


SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
SOBEL_Y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def grayscale(image):
    return 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]


def sobel_loss(prediction, target):
    kernel_x = SOBEL_X.to(prediction.device)
    kernel_y = SOBEL_Y.to(prediction.device)
    pred = grayscale(prediction)
    truth = grayscale(target)
    pred_mag = torch.sqrt(F.conv2d(pred, kernel_x, padding=1) ** 2 + F.conv2d(pred, kernel_y, padding=1) ** 2 + 1e-8)
    truth_mag = torch.sqrt(F.conv2d(truth, kernel_x, padding=1) ** 2 + F.conv2d(truth, kernel_y, padding=1) ** 2 + 1e-8)
    return torch.mean(torch.abs(pred_mag - truth_mag))


def cast_loss(prediction):
    means = prediction.mean(dim=(2, 3))
    green_over_red = torch.relu(means[:, 1] - means[:, 0])
    blue_over_red = torch.relu(means[:, 2] - means[:, 0])
    return torch.mean(green_over_red + 0.5 * blue_over_red)


def objective(restored, reformed, raw, reference):
    l1 = torch.mean(torch.abs(restored - reference))
    sobel = sobel_loss(restored, reference)
    cycle = torch.mean(torch.abs(reformed - raw))
    cast = cast_loss(restored)
    total = LOSS_W["l1"] * l1 + LOSS_W["sobel"] * sobel + LOSS_W["cycle"] * cycle + LOSS_W["cast"] * cast
    return total, {
        "loss": float(total.detach()),
        "l1": float(l1.detach()),
        "sobel": float(sobel.detach()),
        "cycle": float(cycle.detach()),
        "cast": float(cast.detach()),
    }


def batch_psnr(prediction, target):
    scores = []
    for pred, truth in zip(prediction, target):
        mse = torch.mean((pred - truth) ** 2).item()
        scores.append(99.0 if mse <= 1e-12 else 10.0 * np.log10(1.0 / mse))
    return float(np.mean(scores))


def train_one(name, use_gate, device):
    os.makedirs(RUN, exist_ok=True)
    destination = os.path.join(RUN, f"{name}.pt")
    history_path = os.path.join(RUN, f"{name}_history.csv")
    set_reproducibility_seed(SEED)
    head = TransmissionResidualHead(use_gate=use_gate).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    train_loader = DataLoader(HeadSamples(os.path.join(CACHE, "train.npz")), batch_size=BATCH, shuffle=True, num_workers=0)
    valid = np.load(os.path.join(CACHE, "valid.npz"))
    valid_raw = torch.from_numpy(valid["raw"].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    valid_eurm = torch.from_numpy(valid["eurm"].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    valid_ref = torch.from_numpy(valid["reference"].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    best_loss = None
    history = []
    print(f"Training {name}: {sum(p.numel() for p in head.parameters())} parameters, gate={use_gate}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        head.train()
        totals = []
        for raw, enhanced, reference in train_loader:
            raw, enhanced, reference = raw.to(device), enhanced.to(device), reference.to(device)
            restored, reformed = head(raw, enhanced)
            loss, _parts = objective(restored, reformed, raw, reference)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {name} at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            totals.append(float(loss.detach()))
        head.eval()
        losses, psnrs = [], []
        with torch.inference_mode():
            for start in range(0, valid_raw.shape[0], BATCH):
                raw = valid_raw[start:start + BATCH].to(device)
                enhanced = valid_eurm[start:start + BATCH].to(device)
                reference = valid_ref[start:start + BATCH].to(device)
                restored, reformed = head(raw, enhanced)
                loss, _parts = objective(restored, reformed, raw, reference)
                losses.append(float(loss))
                psnrs.append(batch_psnr(restored, reference))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(totals)),
            "val_loss": float(np.mean(losses)),
            "val_psnr": float(np.mean(psnrs)),
        }
        history.append(row)
        print(f"  {name} epoch {epoch}: train {row['train_loss']:.4f} val {row['val_loss']:.4f} valPSNR {row['val_psnr']:.3f}", flush=True)
        if best_loss is None or row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            torch.save({
                "model": head.state_dict(),
                "epoch": epoch,
                "use_gate": use_gate,
                "val_loss": best_loss,
                "loss_weights": LOSS_W,
            }, destination)
    with open(history_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_psnr"])
        writer.writeheader()
        writer.writerows(history)
    return destination


def load_head(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    head = TransmissionResidualHead(use_gate=bool(checkpoint["use_gate"]))
    head.load_state_dict(checkpoint["model"])
    head.to(device).eval()
    return head, checkpoint


def apply_head(head, raw01, enhanced01, device):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(raw01), BATCH):
            raw = torch.from_numpy(np.stack(raw01[start:start + BATCH])).permute(0, 3, 1, 2).to(device)
            enhanced = torch.from_numpy(np.stack(enhanced01[start:start + BATCH])).permute(0, 3, 1, 2).to(device)
            restored, _reformed = head(raw, enhanced)
            outputs.append(restored.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def score_paired(prediction, reference):
    pred = torch.from_numpy(prediction).permute(2, 0, 1).unsqueeze(0)
    truth = torch.from_numpy(reference).permute(2, 0, 1).unsqueeze(0)
    return {
        "psnr": psnr_per_image(pred, truth)[0],
        "ssim": ssim_per_image(pred, truth)[0],
        "uiqm": float(uiqm_image(prediction)),
        "uciqe": float(uciqe_image(prediction)),
        "red_green": float(prediction[:, :, 0].mean() / (prediction[:, :, 1].mean() + 1e-8)),
    }


def paired_interval(delta):
    values = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    draws = values[rng.integers(0, values.size, size=(100000, values.size))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "ci95": [float(low), float(high)],
    }


def stratum(raw01):
    means = raw01.reshape(-1, 3).mean(axis=0)
    luminance = 0.299 * means[0] + 0.587 * means[1] + 0.114 * means[2]
    if luminance < 0.25:
        return "low-light"
    if means[1] > means[0] and means[1] >= means[2]:
        return "green-dominant"
    if means[2] > means[0] and means[2] >= means[1]:
        return "blue-dominant"
    return "other"


def write_rows(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, gate_head, plain_head, transform, device):
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RUN, exist_ok=True)
    test_ids = read_ids("test")
    print(f"Evaluating locked test split ({len(test_ids)})", flush=True)
    raws, refs = [], []
    for image_id in test_ids:
        raw01, ref01 = resize_pair(
            read_rgb(os.path.join(RAW_DIR, image_id)),
            read_rgb(find_reference(image_id)),
            transform,
        )
        raws.append(raw01)
        refs.append(ref01)
    eurm = run_eurm_numpy(model, raws, device)
    gated = apply_head(gate_head, raws, list(eurm), device)
    plain = apply_head(plain_head, raws, list(eurm), device)
    methods = {"input": raws, "e-urm": list(eurm), "trr": list(gated), "residual-only": list(plain)}
    paired_rows = []
    for index, image_id in enumerate(test_ids):
        row = {"filename": image_id, "stratum": stratum(raws[index])}
        for name, images in methods.items():
            metrics = score_paired(images[index], refs[index])
            for key, value in metrics.items():
                row[f"{name}_{key}"] = value
        paired_rows.append(row)
    write_rows(os.path.join(RUN, "uieb_test_metrics.csv"), paired_rows)

    depth_rows = []
    print("Evaluating depth sweep on the locked test references", flush=True)
    for depth in DEPTHS_TEST:
        formed = [degrade_reference(ref, depth) for ref in refs]
        formed_eurm = run_eurm_numpy(model, formed, device)
        formed_trr = apply_head(gate_head, formed, list(formed_eurm), device)
        formed_plain = apply_head(plain_head, formed, list(formed_eurm), device)
        banks = {
            "input": formed,
            "e-urm": list(formed_eurm),
            "trr": list(formed_trr),
            "residual-only": list(formed_plain),
        }
        for name, images in banks.items():
            psnr, ssim, ratio = [], [], []
            for image, ref in zip(images, refs):
                metrics = score_paired(image, ref)
                psnr.append(metrics["psnr"])
                ssim.append(metrics["ssim"])
                ratio.append(metrics["red_green"])
            depth_rows.append({
                "depth": depth,
                "trained_depth": depth in DEPTHS_TRAIN,
                "method": name,
                "psnr": float(np.mean(psnr)),
                "ssim": float(np.mean(ssim)),
                "red_green": float(np.mean(ratio)),
            })
            print(f"  d={depth:.1f} {name}: PSNR {np.mean(psnr):.3f} SSIM {np.mean(ssim):.4f}", flush=True)
    write_rows(os.path.join(RUN, "depth_sweep.csv"), depth_rows)

    def unpaired(split_name, paths):
        print(f"Evaluating {split_name} ({len(paths)})", flush=True)
        images = []
        names = []
        for path in paths:
            rgb = read_rgb(path)
            resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            images.append(resized)
            names.append(os.path.basename(path))
        enhanced = run_eurm_numpy(model, images, device)
        restored = apply_head(gate_head, images, list(enhanced), device)
        plain = apply_head(plain_head, images, list(enhanced), device)
        rows = []
        banks = {"input": images, "e-urm": list(enhanced), "trr": list(restored), "residual-only": list(plain)}
        for index, name in enumerate(names):
            row = {"filename": name, "stratum": stratum(images[index])}
            for method, bank in banks.items():
                row[f"{method}_uiqm"] = float(uiqm_image(bank[index]))
                row[f"{method}_uciqe"] = float(uciqe_image(bank[index]))
            rows.append(row)
        write_rows(os.path.join(RUN, f"{split_name}_noref.csv"), rows)
        return rows, banks, names

    challenge_paths = list_images(UIEB_CHALLENGE)
    challenge_rows, challenge_banks, challenge_names = unpaired("challenge60", challenge_paths)
    euvp_paths = list_images(EUVP_RAW)
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(len(euvp_paths), size=60, replace=False))
    euvp_sample = [euvp_paths[int(i)] for i in chosen]
    with open(os.path.join(RUN, "euvp_dark_sample60.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(euvp_sample))
    euvp_rows, _euvp_banks, _euvp_names = unpaired("euvp_dark60", euvp_sample)

    examples = {
        "test_ids": test_ids,
        "raws": raws,
        "refs": refs,
        "methods": methods,
        "challenge_names": challenge_names,
        "challenge_banks": challenge_banks,
    }
    summary = summarize(paired_rows, depth_rows, challenge_rows, euvp_rows, gate_head, plain_head)
    with open(os.path.join(RUN, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    make_figures(paired_rows, depth_rows, challenge_rows, examples, summary)
    print("Results written to Underwater-attenuation-residual-restoration/runs/results.json", flush=True)
    return summary


def mean_of(rows, key):
    return float(np.mean([row[key] for row in rows]))


def summarize(paired_rows, depth_rows, challenge_rows, euvp_rows, gate_head, plain_head):
    def reference_block(rows):
        block = {}
        for method in ("input", "e-urm", "trr", "residual-only"):
            block[method] = {
                "psnr": mean_of(rows, f"{method}_psnr"),
                "ssim": mean_of(rows, f"{method}_ssim"),
                "uiqm": mean_of(rows, f"{method}_uiqm"),
                "uciqe": mean_of(rows, f"{method}_uciqe"),
                "red_green": mean_of(rows, f"{method}_red_green"),
            }
        deltas = {}
        for metric in ("psnr", "ssim", "uiqm", "uciqe"):
            deltas[metric] = paired_interval([row[f"trr_{metric}"] - row[f"e-urm_{metric}"] for row in rows])
        both_loss = [
            row["filename"] for row in rows
            if row["e-urm_psnr"] < row["input_psnr"] and row["e-urm_ssim"] < row["input_ssim"]
        ]
        recovered = [
            name for name in both_loss
            if next(row for row in rows if row["filename"] == name)["trr_psnr"]
            > next(row for row in rows if row["filename"] == name)["e-urm_psnr"]
        ]
        strata = {}
        for label in ("low-light", "green-dominant", "blue-dominant", "other"):
            subset = [row for row in rows if row["stratum"] == label]
            if not subset:
                continue
            strata[label] = {
                "count": len(subset),
                "trr_minus_eurm_uiqm": paired_interval([row["trr_uiqm"] - row["e-urm_uiqm"] for row in subset]),
                "trr_minus_eurm_psnr": paired_interval([row["trr_psnr"] - row["e-urm_psnr"] for row in subset]),
            }
        return {
            "means": block,
            "trr_minus_eurm": deltas,
            "eurm_both_metrics_below_input": both_loss,
            "those_with_higher_trr_psnr": recovered,
            "strata": strata,
        }

    def noref_block(rows):
        block = {}
        improved = {}
        for method in ("input", "e-urm", "trr", "residual-only"):
            block[method] = {
                "uiqm": mean_of(rows, f"{method}_uiqm"),
                "uciqe": mean_of(rows, f"{method}_uciqe"),
            }
        for method in ("e-urm", "trr", "residual-only"):
            gains = [row[f"{method}_uiqm"] - row["input_uiqm"] for row in rows]
            improved[method] = {
                "uiqm_minus_input": paired_interval(gains),
                "fraction_uiqm_above_input": float(np.mean([gain > 0 for gain in gains])),
            }
        improved["trr_minus_eurm_uiqm"] = paired_interval([row["trr_uiqm"] - row["e-urm_uiqm"] for row in rows])
        improved["trr_minus_eurm_uciqe"] = paired_interval([row["trr_uciqe"] - row["e-urm_uciqe"] for row in rows])
        return {"means": block, "comparisons": improved, "count": len(rows)}

    return {
        "seed": SEED,
        "epochs": EPOCHS,
        "learning_rate": LR,
        "loss_weights": LOSS_W,
        "depths_train": list(DEPTHS_TRAIN),
        "depths_test": list(DEPTHS_TEST),
        "rates_rgb": RATES.tolist(),
        "veil_rgb": VEIL.tolist(),
        "parameters": {
            "trr": int(sum(p.numel() for p in gate_head.parameters())),
            "residual_only": int(sum(p.numel() for p in plain_head.parameters())),
        },
        "uieb_test": reference_block(paired_rows),
        "depth_sweep": depth_rows,
        "challenge60": noref_block(challenge_rows),
        "euvp_dark60": noref_block(euvp_rows),
    }


def save_strip(path, panels, titles):
    count = len(panels)
    figure, axes = plt.subplots(1, count, figsize=(2.3 * count, 2.6))
    for axis, image, title in zip(axes, panels, titles):
        axis.imshow(np.clip(image, 0, 1))
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def make_figures(paired_rows, depth_rows, challenge_rows, examples, summary):
    history_gate = os.path.join(RUN, "trr_history.csv")
    if os.path.isfile(history_gate):
        epochs, train_loss, val_loss = [], [], []
        with open(history_gate, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                epochs.append(int(row["epoch"]))
                train_loss.append(float(row["train_loss"]))
                val_loss.append(float(row["val_loss"]))
        figure, axis = plt.subplots(figsize=(5.2, 3.4))
        axis.plot(epochs, train_loss, marker="o", label="Train loss")
        axis.plot(epochs, val_loss, marker="o", label="Validation loss")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Objective")
        axis.set_title("TRR training on cached pairs")
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(FIG, "training_curve.png"), dpi=160)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.4, 3.6))
    for method, style in (("input", "--"), ("e-urm", "-"), ("trr", "-"), ("residual-only", ":")):
        xs, ys = [], []
        for row in depth_rows:
            if row["method"] == method:
                xs.append(row["depth"])
                ys.append(row["psnr"])
        axis.plot(xs, ys, style, marker="o", label=method)
    axis.set_xlabel("Depth factor")
    axis.set_ylabel("PSNR versus clean reference (dB)")
    axis.set_title("Restoration under known attenuation")
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "depth_psnr.png"), dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.4, 3.6))
    for method in ("input", "e-urm", "trr", "residual-only"):
        xs = [row["depth"] for row in depth_rows if row["method"] == method]
        ys = [row["red_green"] for row in depth_rows if row["method"] == method]
        axis.plot(xs, ys, marker="o", label=method)
    axis.set_xlabel("Depth factor")
    axis.set_ylabel("Mean red / mean green")
    axis.set_title("Red-channel recovery across depth")
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "depth_red_ratio.png"), dpi=160)
    plt.close(figure)

    delta_psnr = [row["e-urm_psnr"] - row["input_psnr"] for row in paired_rows]
    delta_uiqm = [row["e-urm_uiqm"] - row["input_uiqm"] for row in paired_rows]
    figure, axis = plt.subplots(figsize=(5.2, 4.0))
    axis.scatter(delta_psnr, delta_uiqm, s=18, c="#1f4e79")
    axis.axhline(0, color="gray", linewidth=0.8)
    axis.axvline(0, color="gray", linewidth=0.8)
    axis.set_xlabel("E-URM PSNR minus input (dB)")
    axis.set_ylabel("E-URM UIQM minus input")
    axis.set_title("Reference agreement and no-reference UIQM")
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "agreement_scatter.png"), dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    labels = ["input", "e-urm", "trr", "residual-only"]
    data = [[row[f"{name}_uiqm"] for row in challenge_rows] for name in labels]
    axis.boxplot(data, tick_labels=["Input", "E-URM", "TRR", "Residual only"], showfliers=False)
    axis.set_ylabel("UIQM")
    axis.set_title("Challenge-60, no reference")
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "challenge_uiqm.png"), dpi=160)
    plt.close(figure)

    psnr_gain = [row["trr_psnr"] - row["e-urm_psnr"] for row in paired_rows]
    order = np.argsort(psnr_gain)
    picks = [int(order[-1]), int(order[len(order) // 2]), int(order[0])]
    figure, axes = plt.subplots(3, 5, figsize=(10.5, 6.4))
    titles = ["Input", "E-URM", "TRR", "Residual only", "Reference"]
    for row_index, pick in enumerate(picks):
        panels = [
            examples["methods"]["input"][pick],
            examples["methods"]["e-urm"][pick],
            examples["methods"]["trr"][pick],
            examples["methods"]["residual-only"][pick],
            examples["refs"][pick],
        ]
        for column, (image, title) in enumerate(zip(panels, titles)):
            axes[row_index, column].imshow(np.clip(image, 0, 1))
            axes[row_index, column].axis("off")
            if row_index == 0:
                axes[row_index, column].set_title(title, fontsize=9)
        gain = psnr_gain[pick]
        axes[row_index, 0].set_ylabel(f"{examples['test_ids'][pick]}\n{gain:+.2f} dB", fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "uieb_qualitative.png"), dpi=160)
    plt.close(figure)

    gains = [row["trr_uiqm"] - row["e-urm_uiqm"] for row in challenge_rows]
    best = int(np.argmax(gains))
    mid = int(np.argsort(gains)[len(gains) // 2])
    worst = int(np.argmin(gains))
    figure, axes = plt.subplots(3, 4, figsize=(8.4, 6.4))
    for row_index, pick in enumerate((best, mid, worst)):
        for column, name in enumerate(("input", "e-urm", "trr", "residual-only")):
            axes[row_index, column].imshow(np.clip(examples["challenge_banks"][name][pick], 0, 1))
            axes[row_index, column].axis("off")
            if row_index == 0:
                axes[row_index, column].set_title(name, fontsize=9)
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "challenge_qualitative.png"), dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.2, 3.2))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 4)
    axis.axis("off")
    boxes = [
        (0.3, 1.4, 2.2, 1.3, "Raw RGB"),
        (3.0, 2.1, 2.6, 1.2, "E-URM\nfrozen"),
        (3.0, 0.4, 2.6, 1.2, "TRR head\nA, t, residual"),
        (6.3, 1.2, 2.4, 1.5, "Gate g(t)\nrestored RGB"),
        (9.3, 1.4, 2.3, 1.3, "Formation\ncycle loss"),
    ]
    for x, y, w, h, text in boxes:
        axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                       facecolor="#e8f1fb", edgecolor="#1f4e79", linewidth=1.2))
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    axis.annotate("", xy=(3.0, 2.7), xytext=(2.5, 2.05), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    axis.annotate("", xy=(3.0, 1.0), xytext=(2.5, 2.0), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    axis.annotate("", xy=(6.3, 2.0), xytext=(5.6, 2.7), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    axis.annotate("", xy=(6.3, 1.9), xytext=(5.6, 1.0), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    axis.annotate("", xy=(9.3, 2.05), xytext=(8.7, 2.0), arrowprops=dict(arrowstyle="->", color="#1f4e79"))
    axis.set_title("Frozen enhancement plus transmission-residual restoration")
    figure.tight_layout()
    figure.savefig(os.path.join(FIG, "architecture.png"), dpi=160)
    plt.close(figure)
    print("Figures saved", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["cache", "train", "eval", "all"], default="all")
    args = parser.parse_args()
    device = torch.device("cpu")
    _train_transform, val_transform = create_improved_transforms(256)
    model, epoch = load_eurm(device)
    print(f"Loaded frozen E-URM epoch {epoch}", flush=True)
    if args.phase in ("cache", "all"):
        cache_training_arrays(model, val_transform, device)
    if args.phase in ("train", "all"):
        train_one("trr", True, device)
        train_one("residual_only", False, device)
    if args.phase in ("eval", "all"):
        gate_head, _gate_ckpt = load_head(os.path.join(RUN, "trr.pt"), device)
        plain_head, _plain_ckpt = load_head(os.path.join(RUN, "residual_only.pt"), device)
        evaluate(model, gate_head, plain_head, val_transform, device)


if __name__ == "__main__":
    main()
