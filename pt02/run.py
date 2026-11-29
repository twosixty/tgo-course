
"""Работа 2 заочного отделения.
Задание: part-time/assignments/02/README.md.

Запуск: python pt02/run.py
Для CI: python pt02/run.py --fast

Слияния BPE берутся из pt01/artifacts/bpe.json.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import Counter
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
LR = 0.001
PROMPT = "князь андрей"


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
            tuple(pair) for pair in data["merges"]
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


# Формирование случайных батчей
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

    mask: torch.Tensor


    def __init__(self, d_model, n_heads, context):
        super().__init__()

        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)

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

        scores = (
            q @ k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        scores = scores.masked_fill(
            ~self.mask[:length, :length],
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        result = weights @ v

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


# Блок трансформера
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

        x = x + self.attention(
            self.norm1(x)
        )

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

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            context,
            d_model
        )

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

        return self.output(x)


# Расчет кросс-энтропии
def calculate_loss(logits, targets):

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1)
    )


# Генерация текста
@torch.no_grad()
def generate(model, tokenizer, prompt,
             max_new_tokens, temperature=1.0,
             top_p=None, seed=SEED):

    if temperature < 0:
        raise ValueError(
            "Некорректная температура"
        )

    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("Некорректный top_p")

    model.eval()

    device = next(model.parameters()).device

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    prompt_words = re.findall(
        r"[а-я]+(?:-[а-я]+)*",
        prompt.lower().replace("ё", "е")
    )

    prompt_ids = tokenizer.encode(prompt_words)

    ids = list(prompt_ids)
    new_ids = []

    for _ in range(max_new_tokens):

        x = torch.tensor(
            [ids[-model.context:]],
            dtype=torch.long,
            device=device
        )

        logits = model(x)[0, -1]

        # Жадная генерация
        if temperature == 0:

            next_id = int(
                torch.argmax(logits).item()
            )

        else:

            logits = logits / temperature

            # Nucleus sampling (top-p)
            if top_p is not None:

                sorted_logits, sorted_ids = (
                    torch.sort(
                        logits,
                        descending=True
                    )
                )

                probs = F.softmax(
                    sorted_logits,
                    dim=-1
                )

                cumulative = torch.cumsum(
                    probs,
                    dim=-1
                )

                remove = (
                    cumulative - probs >= top_p
                )

                sorted_logits = (
                    sorted_logits.masked_fill(
                        remove,
                        float("-inf")
                    )
                )

                probs = F.softmax(
                    sorted_logits,
                    dim=-1
                )

                selected = torch.multinomial(
                    probs,
                    num_samples=1,
                    generator=rng
                )

                next_id = int(
                    sorted_ids[selected].item()
                )

            else:

                probs = F.softmax(
                    logits,
                    dim=-1
                )

                next_id = int(
                    torch.multinomial(
                        probs,
                        num_samples=1,
                        generator=rng
                    ).item()
                )

        ids.append(next_id)
        new_ids.append(next_id)

    return tokenizer.decode(ids), new_ids


# Поиск первой повторившейся четверки токенов
def first_repeat(ids):

    seen = set()

    for i in range(len(ids) - 3):

        group = tuple(ids[i:i + 4])

        if group in seen:
            return i

        seen.add(group)

    return None


# Оценка ошибки на фиксированных окнах
@torch.no_grad()
def evaluate_loss(model, windows):

    model.eval()

    x, y = windows

    logits = model(x)

    return calculate_loss(logits, y).item()


# Сохранение JSON
def save_json(filename, data):

    path = ARTIFACTS / filename

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("Сохранено:", path)


# Обучение модели
def train_model(model, tokenizer,
                train_data, val_data,
                steps, batch_size,
                interval, fast, device):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    # Фиксированные окна для проверки
    train_windows = get_batch(
        train_data, 20, CONTEXT, device
    )

    val_windows = get_batch(
        val_data, 20, CONTEXT, device
    )

    curve = []
    samples = []

    sample_steps = (
        {0, 50, 100, steps}
        if fast
        else {0, 100, 500, steps}
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    started = time.perf_counter()

    # Проверка до начала обучения
    train_loss = evaluate_loss(
        model, train_windows
    )

    val_loss = evaluate_loss(
        model, val_windows
    )

    curve.append({
        "step": 0,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    print(
        f"Шаг 0/{steps} | "
        f"train_loss={train_loss:.4f} | "
        f"val_loss={val_loss:.4f}",
        flush=True
    )

    text, _ = generate(
        model,
        tokenizer,
        PROMPT,
        max_new_tokens=60,
        temperature=0.8
    )

    samples.append({
        "step": 0,
        "text": text
    })

    print("\nОбразец на шаге 0:", text)

    accumulated_loss = 0.0
    accumulated_steps = 0

    # Основной цикл обучения
    for step in range(1, steps + 1):

        model.train()

        x, y = get_batch(
            train_data,
            batch_size,
            CONTEXT,
            device
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        loss = calculate_loss(logits, y)

        loss.backward()

        optimizer.step()

        accumulated_loss += loss.item()
        accumulated_steps += 1

        # Запись кривой обучения
        if step % interval == 0 or step == steps:

            train_loss = (
                accumulated_loss
                / accumulated_steps
            )

            val_loss = evaluate_loss(
                model,
                val_windows
            )

            curve.append({
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss
            })

            elapsed = (
                time.perf_counter() - started
            )

            print(
                f"Шаг {step}/{steps} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"время={elapsed:.1f} сек.",
                flush=True
            )

            accumulated_loss = 0.0
            accumulated_steps = 0

        # Промежуточные образцы генерации
        if step in sample_steps:

            text, _ = generate(
                model,
                tokenizer,
                PROMPT,
                max_new_tokens=60,
                temperature=0.8
            )

            samples.append({
                "step": step,
                "text": text
            })

            print(
                f"\nОбразец на шаге {step}:",
                text,
                flush=True
            )

    if device.type == "cuda":
        torch.cuda.synchronize()

    train_minutes = (
        time.perf_counter() - started
    ) / 60

    # Сохранение кривой обучения
    with (ARTIFACTS / "train_curve.csv").open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "train_loss",
                "val_loss"
            ]
        )

        writer.writeheader()
        writer.writerows(curve)

    save_json("samples.json", {
        "prompt": PROMPT,
        "temperature": 0.8,
        "samples": samples
    })

    return train_minutes


# Итоговое сравнение режимов генерации
def generation_experiment(model, tokenizer, fast):

    max_new_tokens = 40 if fast else 80

    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9)
    ]

    runs = []

    print("\nИтоговая генерация:")

    for name, temperature, top_p in modes:

        text, ids = generate(
            model,
            tokenizer,
            PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )

        result = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": text,
            "ids": ids,
            "n_tokens": len(ids)
        }

        if name == "greedy":

            result["loop_start"] = (
                first_repeat(ids)
            )

        runs.append(result)

        print(f"\nРежим: {name}")
        print(text)

        if name == "greedy":

            print(
                "Начало зацикливания:",
                result["loop_start"]
            )

    save_json("generation.json", {
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": max_new_tokens,
        "runs": runs
    })


# Оценка биграммной модели
def evaluate_bigram(train_words, eval_words):

    alpha = 0.01

    vocab_size = len(set(train_words)) + 1

    bigrams = Counter(
        zip(train_words, train_words[1:])
    )

    contexts = Counter(train_words[:-1])

    total_nats = 0.0

    for prev, word in zip(
        eval_words,
        eval_words[1:]
    ):

        probability = (
            bigrams[(prev, word)] + alpha
        ) / (
            contexts[prev]
            + alpha * vocab_size
        )

        total_nats -= math.log(probability)

    nats_per_word = (
        total_nats / len(eval_words)
    )

    return {
        "tokens": len(eval_words) - 1,
        "nats_total": total_nats,
        "nats_per_word": nats_per_word,
        "ppl_per_word": math.exp(nats_per_word),
        "alpha": alpha
    }


# Оценка трансформера на том же тексте
@torch.no_grad()
def evaluate_transformer(model, tokenizer,
                         eval_words, device):

    model.eval()

    ids = torch.tensor(
        tokenizer.encode(eval_words),
        dtype=torch.long,
        device=device
    )

    total_nats = 0.0
    token_count = 0

    stride = CONTEXT // 2

    # Перекрывающиеся окна сохраняют часть контекста.
    # Каждый целевой токен учитывается только один раз.
    for start in range(1, len(ids), stride):

        end = min(
            start + stride,
            len(ids)
        )

        left = max(
            0,
            end - 1 - CONTEXT
        )

        x = ids[left:end - 1].unsqueeze(0)

        logits = model(x)[0]

        offset = start - left - 1

        logits = logits[offset:]

        targets = ids[start:end]

        loss = F.cross_entropy(
            logits,
            targets,
            reduction="sum"
        )

        total_nats += loss.item()
        token_count += len(targets)

    assert token_count == len(ids) - 1

    nats_per_word = (
        total_nats / len(eval_words)
    )

    return {
        "tokens": token_count,
        "nats_total": total_nats,
        "nats_per_word": nats_per_word,
        "ppl_per_word": math.exp(nats_per_word)
    }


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

    if device.type == "cuda":

        torch.cuda.manual_seed_all(SEED)

        torch.set_float32_matmul_precision(
            "high"
        )

    else:

        torch.set_num_threads(
            min(4, os.cpu_count() or 1)
        )

    steps = 200 if args.fast else 2000
    batch_size = 16 if args.fast else 32
    interval = 25 if args.fast else 100

    print("Устройство:", device)

    if device.type == "cuda":

        print(
            "Видеокарта:",
            torch.cuda.get_device_name(0)
        )

    # 1. Подготовка данных
    words = load_corpus()

    split = int(len(words) * 0.9)

    train_words = words[:split]
    val_words = words[split:]

    tokenizer = BPETokenizer(args.bpe, words)

    vocab_size = len(tokenizer.vocab)

    print("\nВсего слов:", len(words))
    print("Размер словаря:", vocab_size)
    print("Слияний BPE:", len(tokenizer.merges))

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

    print("\nКоличество параметров:", n_params)

    # 3. Обучение
    print("\nНачинаем обучение...")
    print("Количество шагов:", steps)
    print("Размер батча:", batch_size)
    print("Learning rate:", LR)

    train_minutes = train_model(
        model,
        tokenizer,
        train_data,
        val_data,
        steps,
        batch_size,
        interval,
        args.fast,
        device
    )

    print(
        "\nВремя обучения:",
        round(train_minutes, 2),
        "мин."
    )

    # 4. Сохранение конфигурации
    save_json("tiny_config.json", {
        "vocab_size": vocab_size,
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": n_params,
        "steps": steps,
        "batch": batch_size,
        "lr": LR,
        "seed": SEED,
        "train_tokens": len(train_data),
        "val_tokens": len(val_data),
        "bpe_merges": len(tokenizer.merges),
        "train_minutes": train_minutes,
        "device": str(device)
    })

    # 5. Четыре режима генерации
    generation_experiment(
        model,
        tokenizer,
        args.fast
    )

    # 6. Сравнение моделей
    eval_words = val_words[
        :300 if args.fast else 2000
    ]

    bigram_result = evaluate_bigram(
        train_words,
        eval_words
    )

    tiny_result = evaluate_transformer(
        model,
        tokenizer,
        eval_words,
        device
    )

    save_json("eval.json", {
        "words": len(eval_words),
        "bigram": bigram_result,
        "tiny": tiny_result
    })

    print("\nСравнение моделей:")
    print("Количество слов:", len(eval_words))

    print(
        "Биграммная модель, нат/слово:",
        round(
            bigram_result["nats_per_word"],
            4
        )
    )

    print(
        "Трансформер, нат/слово:",
        round(
            tiny_result["nats_per_word"],
            4
        )
    )

    print(
        "Перплексия биграммной модели:",
        round(
            bigram_result["ppl_per_word"],
            2
        )
    )

    print(
        "Перплексия трансформера:",
        round(
            tiny_result["ppl_per_word"],
            2
        )
    )

    print("\nЛабораторная работа №2 завершена.")


if __name__ == "__main__":
    main()
