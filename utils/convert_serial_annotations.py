"""
Converte as anotações do número de série exportadas do Roboflow para o formato do detector.

O Roboflow renomeia as imagens (`..._jpg.rf.<hash>.jpg`) e guarda o nome original em
`images[].extra.name`. Este script troca o `file_name` pelo nome original, deixa uma
classe só ("serial", id 1) e mantém as imagens sem caixa: elas são os negativos
(o serial não aparece ou não dá para enxergar). O arquivo original não é alterado.

Se a imagem de destino tiver outro tamanho que a do Roboflow, as caixas são
reescaladas para o tamanho de destino.

Uso, na raiz do projeto:
    python utils/convert_serial_annotations.py
    python utils/convert_serial_annotations.py --preview 24   # desenha 24 fotos para conferir
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

SOURCE = Path("data/annotations/_annotations.coco.json")
OUTPUT = Path("data/annotations/serial_instances.json")
IMAGES = Path("data/preprocessed_images/PSP_EXTRATLEITIMPL_030726_0121_preprocessed")
SERIAL_CATEGORY = "serialnumber"


def convert(source: Path, images_dir: Path) -> dict:
    with source.open(encoding="utf-8") as f:
        data = json.load(f)
    category_ids = {c["id"] for c in data["categories"] if c["name"] == SERIAL_CATEGORY}

    images, scale = [], {}
    for image in data["images"]:
        name = image.get("extra", {}).get("name") or image["file_name"]
        path = images_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Imagem original não encontrada: {path}")
        width, height = Image.open(path).size
        scale[image["id"]] = (width / image["width"], height / image["height"])
        images.append({"id": image["id"], "file_name": name, "width": width, "height": height})

    annotations = []
    for annotation in data["annotations"]:
        if annotation["category_id"] not in category_ids:
            continue
        sx, sy = scale[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        bbox = [round(x * sx, 2), round(y * sy, 2), round(w * sx, 2), round(h * sy, 2)]
        annotations.append({
            "id": len(annotations) + 1,
            "image_id": annotation["image_id"],
            "category_id": 1,
            "bbox": bbox,
            "area": round(bbox[2] * bbox[3], 2),
            "iscrowd": 0,
        })

    return {
        "info": {"description": f"Serial do medidor, convertido de {source.name} (Roboflow)"},
        "categories": [{"id": 1, "name": "serial", "supercategory": ""}],
        "images": images,
        "annotations": annotations,
    }


def preview(data: dict, images_dir: Path, output: Path, count: int, seed: int = 0) -> None:
    """Painel com as caixas convertidas desenhadas sobre as fotos pré-processadas."""
    boxes = {}
    for annotation in data["annotations"]:
        boxes.setdefault(annotation["image_id"], []).append(annotation["bbox"])
    with_box = [image for image in data["images"] if image["id"] in boxes]
    chosen = random.Random(seed).sample(with_box, min(count, len(with_box)))

    cell, columns = (360, 480), 6
    rows = (len(chosen) + columns - 1) // columns
    panel = Image.new("RGB", (cell[0] * columns, cell[1] * max(1, rows)), "white")
    for index, image in enumerate(chosen):
        photo = Image.open(images_dir / image["file_name"]).convert("RGB")
        draw = ImageDraw.Draw(photo)
        for x, y, w, h in boxes[image["id"]]:
            draw.rectangle([x, y, x + w, y + h], outline="lime", width=2)
        photo.thumbnail(cell)
        panel.paste(photo, ((index % columns) * cell[0], (index // columns) * cell[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output)
    print(f"Conferência: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--images", type=Path, default=IMAGES, help="Fotos pré-processadas do lote anotado")
    parser.add_argument("--preview", type=int, default=0, help="Desenha N fotos com caixa em <output>_preview.png")
    args = parser.parse_args()

    data = convert(args.source, args.images)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    with_box = len({a["image_id"] for a in data["annotations"]})
    print(f"{args.output}: {len(data['images'])} imagens, {len(data['annotations'])} caixas "
          f"em {with_box} imagens, {len(data['images']) - with_box} negativas")
    if args.preview:
        preview(data, args.images, args.output.with_name(args.output.stem + "_preview.png"), args.preview)


if __name__ == "__main__":
    main()
