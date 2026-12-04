"""Reconhecedor do número de série da etiqueta do medidor: CNN + BiLSTM.

O serial tem comprimento variável (a maioria 10 dígitos; alguns 6, 7 ou 8), então
há duas cabeças possíveis, escolhidas pela acurácia exata de validação:

- "ctc": uma saída por coluna da imagem (48 colunas), com a classe "vazio" do CTC.
  A leitura sai do decodificador guloso (junta repetidos e tira os vazios).
- "fixed": MAX_LENGTH posições fixas, alinhadas à esquerda, cada uma com 10
  dígitos + "vazio" (fim do serial).

A confiança é a menor probabilidade entre os caracteres lidos (como no OCR do
display): basta um dígito duvidoso para o serial todo ser duvidoso.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import v2

MAX_LENGTH = 10
BLANK = 10  # classe "vazio" nas duas cabeças
NUM_CLASSES = 11
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 192
NUM_COLUMNS = IMAGE_WIDTH // 4
HEADS = ("ctc", "fixed")


def load_serial(path: Path) -> np.ndarray:
    """Recorte do serial em tons de cinza, esticado para o tamanho de entrada da rede."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Serial crop not found: {path}")
    return cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)


def train_transform() -> v2.Compose:
    """Imita a variação real: caixa deslocada, etiqueta inclinada, foto borrada ou escura."""
    return v2.Compose([
        v2.RandomAffine(degrees=3, translate=(0.03, 0.08), scale=(0.92, 1.06), shear=4),
        v2.ColorJitter(brightness=0.5, contrast=0.5),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
        v2.ToDtype(torch.float32, scale=True),
    ])


def eval_transform() -> v2.Compose:
    return v2.Compose([v2.ToDtype(torch.float32, scale=True)])


class SerialDataset(Dataset):
    """Recortes do serial em memória (32 x 192 cada) e o serial esperado ("" = desconhecido)."""

    def __init__(self, images: list[np.ndarray], labels: list[str] | None = None, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform or eval_transform()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.transform(torch.from_numpy(self.images[index])[None])
        image = (image - image.mean()) / (image.std() + 1e-6)
        return image, self.labels[index] if self.labels is not None else ""


def collate(batch):
    images, labels = zip(*batch)
    return torch.stack(images), list(labels)


def fixed_targets(labels: list[str]) -> torch.Tensor:
    """Posições fixas alinhadas à esquerda; o que sobra é "vazio"."""
    return torch.tensor(
        [[int(c) for c in label] + [BLANK] * (MAX_LENGTH - len(label)) for label in labels],
        dtype=torch.long,
    )


def _conv(in_channels: int, out_channels: int) -> list[nn.Module]:
    return [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]


class SerialReader(nn.Module):
    """CNN estilo VGG que reduz a altura a 1 (48 colunas), BiLSTM e a cabeça escolhida."""

    def __init__(self, head: str = "ctc"):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head deve ser um de {HEADS}: {head!r}")
        self.head_type = head
        self.features = nn.Sequential(
            *_conv(1, 64), nn.MaxPool2d(2),               # 16 x 96
            *_conv(64, 128), nn.MaxPool2d(2),             # 8 x 48
            *_conv(128, 256), *_conv(256, 256),
            nn.MaxPool2d((2, 1)),                         # 4 x 48
            *_conv(256, 256), *_conv(256, 256),
            nn.MaxPool2d((2, 1)),                         # 2 x 48
            nn.Conv2d(256, 256, (2, 1), bias=False),      # 1 x 48
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        if head == "ctc":
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, NUM_CLASSES))
        else:
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(NUM_COLUMNS * 256, MAX_LENGTH * NUM_CLASSES))

    def forward(self, x):
        """ctc: logits (N, 48, 11); fixed: logits (N, 10, 11)."""
        features = self.features(x).squeeze(2).permute(0, 2, 1)  # (N, 48, 256)
        features, _ = self.rnn(features)
        if self.head_type == "ctc":
            return self.head(features)
        return self.head(features.flatten(1)).view(-1, MAX_LENGTH, NUM_CLASSES)


def decode(logits: torch.Tensor, head: str) -> list[tuple[str, float]]:
    """Serial lido e confiança (menor probabilidade entre os caracteres lidos)."""
    probability, classes = logits.float().softmax(-1).max(-1)
    results = []
    for row, scores in zip(classes.tolist(), probability.tolist()):
        if head == "ctc":
            # Guloso: cada sequência de colunas iguais vira um caractere; "vazio" separa repetidos
            chars, confidences, previous = [], [], BLANK
            for value, score in zip(row, scores):
                if value != BLANK and value != previous:
                    chars.append(str(value))
                    confidences.append(score)
                elif value != BLANK and value == previous:
                    confidences[-1] = max(confidences[-1], score)
                previous = value
            results.append(("".join(chars), min(confidences) if confidences else 0.0))
        else:
            # O serial termina no primeiro "vazio"; as posições depois dele também contam na confiança
            text = ""
            for value in row:
                if value == BLANK:
                    break
                text += str(value)
            results.append((text, min(scores) if text else 0.0))
    return results


def load_serial_recognizer(checkpoint_path: Path, device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SerialReader(checkpoint.get("head", "ctc"))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def recognize(model, images: list[np.ndarray], device, batch_size: int = 256) -> list[tuple[str, float]]:
    """(serial, confiança) de cada recorte."""
    loader = torch.utils.data.DataLoader(SerialDataset(images), batch_size=batch_size, collate_fn=collate)
    results = []
    for batch, _ in loader:
        results += decode(model(batch.to(device)).cpu(), model.head_type)
    return results
