
"""Работа 2 заочного отделения.
Задание: part-time/assignments/02/README.md.

Запуск: python pt02/run.py
Для CI: python pt02/run.py --fast

Слияния BPE берутся из pt01/artifacts/bpe.json.
"""

import argparse
import json
import random
import re
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS = HERE.parent / "pt01" / "corpus.txt"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/"
    "word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)

SEED = 42
CONTEXT = 128
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512


# Загрузка и обработка корпуса
def load_corpus():
    if not CORPUS.exists():
        print("Скачивание корпуса...")
        urlretrieve(CORPUS_URL, CORPUS)

    text = CORPUS.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")

    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


# Токенизатор BPE из первой работы
class BPETokenizer:

    def __init__(self, path, words):
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        self.merges = [
            tuple(pair)
            for pair in data["merges"]
        ]

        self.ranks = {
            pair: rank
            for rank, pair in enumerate(self.merges)
        }

        vocab = {
            char
            for word in words
            for char in word
        }

        vocab.add("</w>")

        for left, right in self.merges:
            vocab.add(left + right)

        self.vocab = sorted(vocab)

        self.stoi = {
            token: i
            for i, token in enumerate(self.vocab)
        }

        self.itos = {
            i: token
            for token, i in self.stoi.items()
        }

    @lru_cache(maxsize=None)
    def encode_word(self, word):
        symbols = list(word) + ["</w>"]

        while len(symbols) > 1:
            candidates = []

            for i, pair in enumerate(
                zip(symbols, symbols[1:])
            ):
                if pair in self.ranks:
                    candidates.append(
                        (self.ranks[pair], i)
                    )

            if not candidates:
                break

            _, i = min(candidates)

            symbols[i:i + 2] = [
                symbols[i] + symbols[i + 1]
            ]

        return tuple(symbols)

    def encode(self, words):
        return [
            self.stoi[token]
            for word in words
            for token in self.encode_word(word)
        ]

    def decode(self, ids):
        text = "".join(
            self.itos[i] for i in ids
        )

        return text.replace("</w>", " ").strip()


# Формирование обучающих батчей
def get_batch(data, batch_size, context, device):

    starts = torch.randint(
        0,
        len(data) - context,
        (batch_size,)
    )

    positions = (
        starts[:, None]
        + torch.arange(context)[None, :]
    )

    x = data[positions]
    y = data[positions + 1]

    return x.to(device), y.to(device)


# Многоголовое внимание с причинной маской
class CausalSelfAttention(nn.Module):

    def __init__(self, d_model, n_heads, context):
        super().__init__()

        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Матрицы запросов, ключей и значений
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.output = nn.Linear(d_model, d_model)

        # Маска запрещает смотреть на будущие токены
        mask = torch.tril(
            torch.ones(
                context,
                context,
                dtype=torch.bool
            )
        )

        self.register_buffer("mask", mask)

    def forward(self, x):

        batch, length, channels = x.shape

        # Разделение на головы внимания
        q = self.query(x).reshape(
            batch, length,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = self.key(x).reshape(
            batch, length,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = self.value(x).reshape(
            batch, length,
            self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Оценки внимания
        scores = (
            q @ k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        # Применение причинной маски
        scores = scores.masked_fill(
            ~self.mask[:length, :length],
            float("-inf")
        )

        # Преобразование оценок в вероятности
        weights = F.softmax(scores, dim=-1)

        # Взвешенная сумма значений
        result = weights @ v

        # Объединение голов
        result = result.transpose(1, 2)

        result = result.contiguous().reshape(
            batch, length, channels
        )

        return self.output(result)


# Полносвязная сеть
class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)


# Один блок трансформера
class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads,
                 d_ff, context):

        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.attention = CausalSelfAttention(
            d_model,
            n_heads,
            context
        )

        self.feed_forward = FeedForward(
            d_model,
            d_ff
        )

    def forward(self, x):

        # Внимание и остаточная связь
        x = x + self.attention(
            self.norm1(x)
        )

        # Полносвязная сеть и остаточная связь
        x = x + self.feed_forward(
            self.norm2(x)
        )

        return x


# Полная архитектура трансформера
class TinyTransformer(nn.Module):

    def __init__(self, vocab_size,
                 d_model=D_MODEL,
                 n_layers=N_LAYERS,
                 n_heads=N_HEADS,
                 d_ff=D_FF,
                 context=CONTEXT):

        super().__init__()

        self.context = context

        # Эмбеддинги токенов и позиций
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            context,
            d_model
        )

        # Последовательность блоков
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    context
                )
                for _ in range(n_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)

        self.output = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        self.apply(self.init_weights)

    # Инициализация случайных весов
    @staticmethod
    def init_weights(module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    # Прямой проход нейросети
    def forward(self, ids):

        batch, length = ids.shape

        if length > self.context:
            raise ValueError(
                "Превышен размер контекста"
            )

        positions = torch.arange(
            length,
            device=ids.device
        )

        tokens = self.token_embedding(ids)

        pos = self.position_embedding(
            positions
        )

        x = tokens + pos

        x = self.blocks(x)

        x = self.norm(x)

        logits = self.output(x)

        return logits


# Расчет ошибки предсказания
def calculate_loss(logits, targets):

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1)
    )


def main() -> None:

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--fast",
        action="store_true",
        help="быстрый режим для CI"
    )

    ap.add_argument(
        "--bpe",
        type=Path,
        default=BPE,
        help="путь к токенизатору BPE"
    )

    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Устройство:", device)

    if device.type == "cuda":
        print(
            "Видеокарта:",
            torch.cuda.get_device_name(0)
        )

    # 1. Подготовка корпуса
    words = load_corpus()

    split = int(len(words) * 0.9)

    train_words = words[:split]
    val_words = words[split:]

    print("\nВсего слов:", len(words))
    print("Обучающая выборка:", len(train_words))
    print("Проверочная выборка:", len(val_words))

    tokenizer = BPETokenizer(args.bpe, words)

    vocab_size = len(tokenizer.vocab)

    print("\nРазмер словаря:", vocab_size)
    print(
        "Количество слияний BPE:",
        len(tokenizer.merges)
    )

    print("\nТокенизация корпуса...")

    train_data = torch.tensor(
        tokenizer.encode(train_words),
        dtype=torch.long
    )

    val_data = torch.tensor(
        tokenizer.encode(val_words),
        dtype=torch.long
    )

    print("Обучающих токенов:", len(train_data))
    print("Проверочных токенов:", len(val_data))

    # 2. Создание трансформера
    model = TinyTransformer(
        vocab_size=vocab_size
    ).to(device)

    n_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nКонфигурация трансформера:")
    print("Размер эмбеддинга:", D_MODEL)
    print("Количество слоев:", N_LAYERS)
    print("Количество голов:", N_HEADS)
    print("Размер Feed Forward:", D_FF)
    print("Размер контекста:", CONTEXT)
    print("Количество параметров:", n_params)

    # 3. Проверка прямого прохода
    batch_size = 16 if args.fast else 32

    x, y = get_batch(
        train_data,
        batch_size,
        CONTEXT,
        device
    )

    logits = model(x)

    print("\nПроверка размерностей:")
    print("Вход:", x.shape)
    print("Цели:", y.shape)
    print("Логиты:", logits.shape)

    assert logits.shape == (
        batch_size,
        CONTEXT,
        vocab_size
    )

    # 4. Проверка начальной ошибки
    loss = calculate_loss(logits, y)

    print("\nНачальный loss:", loss.item())

    # Проверка обратного распространения
    loss.backward()

    gradients_ok = all(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
    )

    print(
        "Проверка градиентов:",
        gradients_ok
    )

    assert gradients_ok

    model.zero_grad(set_to_none=True)

    # 5. Проверка причинной маски
    model.eval()

    with torch.no_grad():

        original = x[:1].clone()

        changed = original.clone()

        changed[:, CONTEXT // 2:] = (
            changed[:, CONTEXT // 2:] + 1
        ) % vocab_size

        out1 = model(original)
        out2 = model(changed)

        mask_ok = torch.allclose(
            out1[:, :CONTEXT // 2],
            out2[:, :CONTEXT // 2],
            atol=1e-5,
            rtol=1e-4
        )

    print(
        "Проверка причинной маски:",
        mask_ok
    )

    assert mask_ok

    print("\nАрхитектура трансформера готова.")


if __name__ == "__main__":
    main()
