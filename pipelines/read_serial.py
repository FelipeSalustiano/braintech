"""Lê o número de série de cada foto com o reconhecedor do serial treinado.

Entrada: a pasta de recortes do serial de um lote (saída do crop_detector.py rodado
com o detector de serial, com manifest.csv).
Saída, em `output`: serial.csv, uma linha por foto do manifest, com as colunas
image, serial_crop_status, serial_detection_score, serial e serial_confidence.

O serial é informação adicional: não muda o status da leitura do display. A
comparação com o serial do CSV do leiturista é feita na publicação
(src/voltlens_dados.py, cmp_serial).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.serial_recognizer import load_serial, load_serial_recognizer, recognize
from src.device import add_device_argument, resolve_device

DEFAULTS = {
    "input": "data/serial_crops",
    "output": "data/readings",
    "checkpoint": "models/checkpoints/serial_recognizer/best.pt",
}
SERIAL_FIELDS = ["image", "serial_crop_status", "serial_detection_score", "serial", "serial_confidence"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/detector.json"))
    parser.add_argument("--input", type=Path, help="Pasta de recortes do serial de um lote (com manifest.csv)")
    parser.add_argument("--output", type=Path, help="Pasta de saída (a mesma do readings.csv do lote)")
    parser.add_argument("--checkpoint", type=Path)
    add_device_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = {}
    if args.config.is_file():
        with args.config.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
    settings = {**DEFAULTS, **config.get("serial_reading", {})}

    input_path = Path(args.input or settings["input"])
    output_path = Path(args.output or settings["output"])
    checkpoint_path = Path(args.checkpoint or settings["checkpoint"])
    manifest_path = input_path / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path} (rode pipelines/crop_detector.py com o detector de serial antes)")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with manifest_path.open(encoding="utf-8") as manifest_file:
        manifest = list(csv.DictReader(manifest_file))

    device = resolve_device(args.device)
    model = load_serial_recognizer(checkpoint_path, device)
    cropped = [row for row in manifest if row["crop_path"]]
    predictions = recognize(model, [load_serial(Path(row["crop_path"])) for row in cropped], device)
    prediction_by_image = {row["image"]: prediction for row, prediction in zip(cropped, predictions)}

    rows = []
    for row in manifest:
        output = {"image": row["image"], "serial_crop_status": row["status"], "serial_detection_score": row["score"]}
        if row["image"] in prediction_by_image:
            serial, confidence = prediction_by_image[row["image"]]
            output.update({"serial": serial, "serial_confidence": f"{confidence:.4f}"})
        rows.append(output)

    output_path.mkdir(parents=True, exist_ok=True)
    serial_path = output_path / "serial.csv"
    with serial_path.open("w", newline="", encoding="utf-8") as serial_file:
        writer = csv.DictWriter(serial_file, fieldnames=SERIAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    read = sum(1 for row in rows if row.get("serial"))
    print(f"Processed: {len(rows)} | com serial lido: {read} | sem recorte: {len(rows) - len(cropped)} | serial: {serial_path}")


if __name__ == "__main__":
    main()
