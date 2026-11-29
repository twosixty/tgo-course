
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


# Загрузка и обработка корпуса
def load_corpus():
    if not CORPUS.exists():
        print("Скачивание корпуса...")
        urlretrieve(CORPUS_URL, CORPUS)

    text = CORPUS.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")

    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


# Загрузка токенизатора из первой работы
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

        # Восстановление словаря BPE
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

    # Разбиение слова на BPE-токены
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

    # Преобразование слов в номера токенов
    def encode(self, words):
        return [
            self.stoi[token]
            for word in words
            for token in self.encode_word(word)
        ]

    # Обратное преобразование токенов в текст
    def decode(self, ids):
        text = "".join(
            self.itos[i] for i in ids
        )

        return text.replace("</w>", " ").strip()


# Создание обучающих окон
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
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    if device.type == "cuda":
        print("Видеокарта:", torch.cuda.get_device_name(0))

    # Разделение корпуса
    words = load_corpus()

    split = int(len(words) * 0.9)

    train_words = words[:split]
    val_words = words[split:]

    print("\nВсего слов:", len(words))
    print("Обучающая выборка:", len(train_words))
    print("Проверочная выборка:", len(val_words))

    # Загрузка BPE
    tokenizer = BPETokenizer(args.bpe, words)

    print("\nКоличество слияний BPE:",
          len(tokenizer.merges))

    print("Размер словаря:",
          len(tokenizer.vocab))

    # Токенизация корпуса
    print("\nТокенизация корпуса...")

    train_ids = tokenizer.encode(train_words)
    val_ids = tokenizer.encode(val_words)

    train_data = torch.tensor(
        train_ids, dtype=torch.long
    )

    val_data = torch.tensor(
        val_ids, dtype=torch.long
    )

    print("Обучающих токенов:", len(train_data))
    print("Проверочных токенов:", len(val_data))
    print("Всего токенов:",
          len(train_data) + len(val_data))

    # Проверка токенизатора
    prompt = ["князь", "андрей"]

    ids = tokenizer.encode(prompt)

    print("\nПроверка токенизатора:")
    print("Исходный текст:", " ".join(prompt))
    print("Номера токенов:", ids)
    print("Восстановленный текст:",
          tokenizer.decode(ids))

    assert tokenizer.decode(ids) == " ".join(prompt)

    # Проверка формирования батча
    batch_size = 16 if args.fast else 32

    x, y = get_batch(
        train_data,
        batch_size,
        CONTEXT,
        device
    )

    print("\nРазмер входного тензора:", x.shape)
    print("Размер целевого тензора:", y.shape)

    print("Устройство тензора:", x.device)

    assert torch.equal(x[:, 1:], y[:, :-1])

    print("\nПодготовка данных завершена.")


if __name__ == "__main__":
    main()
