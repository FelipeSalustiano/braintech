"""Treina o reconhecedor do número de série com os recortes do serial e os seriais dos CSVs.

Entrada: uma pasta por lote em `crops_root` (saída do crop_detector.py rodado com o
detector de serial, com manifest.csv) e a coluna "Numero do medidor" dos CSVs dos
leituristas, cruzada pelo nome da foto ("Foto do medidor").
Saída, em `output_dir`: best.pt, split.csv (treino/validação/teste por foto),
test_predictions.csv e summary.json.

Só entram seriais numéricos com `min_length` a `max_length` dígitos: os com letras
(ex.: ME69492), os pares "A/B" e os comprimentos sem sentido (19, 21, 32...) ficam fora.
O serial do CSV é digitado ou vem do cadastro, então há algum ruído de rótulo: a
acurácia de teste é um limite inferior da real.
"""

import argparse
import csv
import json
import logging
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.serial_recognizer import (
    BLANK,
    MAX_LENGTH,
    SerialDataset,
    SerialReader,
    collate,
    decode,
    fixed_targets,
    load_serial,
    train_transform,
)
from pipelines.evaluate_ocr import photo_key
from pipelines.train_recognizer import save_checkpoint, split_samples
from src.device import add_device_argument, resolve_device

DEFAULTS = {
    "crops_root": "data/serial_crops",
    "sheets": "data/sheets",
    "output_dir": "models/checkpoints/serial_recognizer",
    "head": "ctc",
    "epochs": 40,
    "batch_size": 64,
    "learning_rate": 0.001,
    "validation_ratio": 0.1,
    "test_ratio": 0.1,
    "seed": 42,
    # Recortes do detector com score abaixo disso ficam fora do treino (caixa duvidosa)
    "min_detection_score": 0.5,
    "min_length": 6,
    "max_length": MAX_LENGTH,
}
CONFIDENCE_LEVELS = [0.0, 0.5, 0.7, 0.9, 0.95]

logger = logging.getLogger(__name__)


def load_serials(sheets: Path, min_length: int, max_length: int) -> dict[str, str]:
    """Nome da foto (sem extensão) -> serial do CSV, só os válidos e sem conflito entre linhas."""
    found: dict[str, set[str]] = {}
    for path in sorted(sheets.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as sheet:
            for row in csv.DictReader(sheet, delimiter=";"):
                photo = (row.get("Foto do medidor") or "").strip()
                serial = (row.get("Numero do medidor") or "").strip()
                if not photo or photo == "NA":
                    continue
                found.setdefault(photo_key(photo), set()).add(serial)
    serials = {}
    for key, values in found.items():
        if len(values) != 1:
            continue  # a mesma foto citada com seriais diferentes não serve de rótulo
        serial = values.pop()
        if re.fullmatch(rf"\d{{{min_length},{max_length}}}", serial):
            serials[key] = serial
    return serials


def load_samples(crops_root: Path, serials: dict[str, str], min_score: float) -> list[dict]:
    """Uma amostra por foto que tem recorte do serial e serial válido no CSV."""
    samples = []
    for manifest_path in sorted(crops_root.glob("*/manifest.csv")):
        with manifest_path.open(encoding="utf-8") as manifest_file:
            for row in csv.DictReader(manifest_file):
                key = photo_key(row["image"])
                if not row["crop_path"] or key not in serials or float(row["score"] or 0) < min_score:
                    continue
                samples.append({
                    "image": row["image"],
                    "lot": manifest_path.parent.name,
                    "crop_path": Path(row["crop_path"]),
                    "label": serials[key],
                })
    return samples


@torch.inference_mode()
def predict(model, loader, device) -> list[tuple[str, float]]:
    model.eval()
    results = []
    for images, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        results += decode(logits.float().cpu(), model.head_type)
    return results


def accuracy_report(predictions: list[tuple[str, float]], labels: list[str]) -> dict:
    """Acurácia exata e cobertura por limiar de confiança."""
    correct = np.array([text == label for (text, _), label in zip(predictions, labels)])
    confidence = np.array([score for _, score in predictions])
    report = {"accuracy": float(correct.mean()) if len(correct) else 0.0, "by_confidence": {}}
    for level in CONFIDENCE_LEVELS:
        accepted = confidence >= level
        report["by_confidence"][str(level)] = {
            "coverage": float(accepted.mean()) if len(accepted) else 0.0,
            "accuracy": float(correct[accepted].mean()) if accepted.any() else 0.0,
        }
    return report


def loss_fn(head: str):
    if head == "fixed":
        criterion = nn.CrossEntropyLoss()

        def fixed_loss(logits, labels):
            targets = fixed_targets(labels).to(logits.device)
            return criterion(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return fixed_loss

    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    def ctc_loss(logits, labels):
        log_probs = logits.float().log_softmax(-1).permute(1, 0, 2)  # (T, N, C)
        targets = torch.tensor([int(c) for label in labels for c in label], dtype=torch.long)
        target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
        input_lengths = torch.full((len(labels),), log_probs.shape[0], dtype=torch.long)
        return criterion(log_probs, targets, input_lengths, target_lengths)
    return ctc_loss


def fit(train_dataset, validation_dataset, settings: dict, device, checkpoint_path: Path):
    """Treina e guarda o melhor checkpoint pela acurácia exata de validação."""
    train_loader = DataLoader(train_dataset, batch_size=settings["batch_size"], shuffle=True, collate_fn=collate, drop_last=True)
    validation_loader = DataLoader(validation_dataset, batch_size=256, collate_fn=collate)
    epochs = settings["epochs"]

    model = SerialReader(settings["head"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=settings["learning_rate"], total_steps=epochs * len(train_loader), pct_start=0.15,
    )
    compute_loss = loss_fn(settings["head"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_accuracy, best_epoch = -1.0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        started, running_loss = time.time(), 0.0
        for images, labels in train_loader:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images.to(device, non_blocking=True))
            loss = compute_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item()

        report = accuracy_report(predict(model, validation_loader, device), validation_dataset.labels)
        logger.info(
            "[%s] Epoch %03d/%03d | loss=%.4f | val_acc=%.4f | %.0fs",
            settings["head"], epoch, epochs, running_loss / len(train_loader), report["accuracy"], time.time() - started,
        )
        if report["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = report["accuracy"], epoch
            save_checkpoint({
                "model_state_dict": model.state_dict(), "epoch": epoch, "head": settings["head"],
                "architecture": f"serial_reader_{settings['head']}",
            }, checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["model_state_dict"])
    return model, best_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/detector.json"))
    parser.add_argument("--head", choices=("ctc", "fixed"), help="Substitui a cabeça do config")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, help="Usa só N amostras (teste rápido)")
    parser.add_argument("--output-dir", help="Substitui o output_dir do config")
    parser.add_argument("--crops-root", help="Substitui o crops_root do config")
    parser.add_argument("--log-file", type=Path, default=Path("logs/serial_recognizer.log"))
    add_device_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = dict(DEFAULTS)
    if args.config.is_file():
        with args.config.open(encoding="utf-8") as config_file:
            settings.update(json.load(config_file).get("serial_recognizer", {}))
    for key in ("head", "epochs", "output_dir", "crops_root"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.log_file, encoding="utf-8")],
    )
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    device = resolve_device(args.device)
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    serials = load_serials(Path(settings["sheets"]), settings["min_length"], settings["max_length"])
    samples = load_samples(Path(settings["crops_root"]), serials, settings["min_detection_score"])
    if not samples:
        raise RuntimeError(f"No samples: run crop_detector.py with the serial checkpoint into {settings['crops_root']}/<lote>")
    if args.limit:
        samples = random.Random(settings["seed"]).sample(samples, min(args.limit, len(samples)))
    splits = split_samples(samples, settings["validation_ratio"], settings["test_ratio"], settings["seed"])
    with (output_dir / "split.csv").open("w", newline="", encoding="utf-8") as split_file:
        writer = csv.writer(split_file)
        writer.writerow(["image", "lot", "split", "label"])
        for name, group in splits.items():
            writer.writerows([s["image"], s["lot"], name, s["label"]] for s in group)
    logger.info("Device: %s | settings: %s", device, json.dumps(settings))
    logger.info("Samples: %s | lengths: %s", {name: len(group) for name, group in splits.items()},
                dict(sorted({n: sum(len(s["label"]) == n for s in samples) for n in {len(s["label"]) for s in samples}}.items())))

    # Tudo em memória: ~10 mil recortes de 32 x 192 são ~60 MB
    datasets = {
        name: SerialDataset(
            [load_serial(s["crop_path"]) for s in group],
            [s["label"] for s in group],
            transform=train_transform() if name == "train" else None,
        )
        for name, group in splits.items()
    }
    model, best_epoch = fit(datasets["train"], datasets["validation"], settings, device, output_dir / "best.pt")

    reports = {}
    for name in ("validation", "test"):
        loader = DataLoader(datasets[name], batch_size=256, collate_fn=collate)
        predictions = predict(model, loader, device)
        reports[name] = accuracy_report(predictions, datasets[name].labels)
        if name == "test":
            with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as predictions_file:
                writer = csv.writer(predictions_file)
                writer.writerow(["image", "lot", "label", "serial", "confidence", "correct"])
                for sample, (text, score) in zip(splits["test"], predictions):
                    writer.writerow([sample["image"], sample["lot"], sample["label"], text, f"{score:.4f}", text == sample["label"]])

    summary = {"best_epoch": best_epoch, "settings": settings, **reports}
    with (output_dir / "summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    logger.info("Best epoch %d | validation acc %.4f | test: %s", best_epoch, reports["validation"]["accuracy"], json.dumps(reports["test"]))


if __name__ == "__main__":
    main()
