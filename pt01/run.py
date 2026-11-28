
"""Работа 1 заочного отделения.
Задание: part-time/assignments/01/README.md.

Запуск: python pt01/run.py
Для CI: python pt01/run.py --fast
Артефакты записываются в pt01/artifacts/.
"""

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlretrieve

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/"
    "word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)

SEED = 42


# Загрузка и обработка корпуса
def load_corpus():
    if not CORPUS.exists():
        print("Скачивание корпуса...")
        urlretrieve(CORPUS_URL, CORPUS)
        print("Корпус скачан.")

    text = CORPUS.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")

    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


# Биграммная языковая модель
class BigramModel:

    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.unigrams = Counter()
        self.bigrams = defaultdict(Counter)
        self.context_counts = Counter()
        self.vocab = []
        self.vocab_size = 0

    def fit(self, words):
        self.unigrams = Counter(words)
        self.bigrams = defaultdict(Counter)
        self.context_counts = Counter()

        self.vocab = sorted(self.unigrams)
        self.vocab_size = len(self.vocab) + 1

        for prev, word in zip(words, words[1:]):
            self.bigrams[prev][word] += 1
            self.context_counts[prev] += 1

    def prob(self, prev, word):
        count = self.bigrams.get(prev, {}).get(word, 0)

        numerator = count + self.alpha
        denominator = (
            self.context_counts[prev]
            + self.alpha * self.vocab_size
        )

        return numerator / denominator

    def generate(self, start, length=30,
                 temperature=1.0, rng=None):

        if temperature <= 0:
            raise ValueError(
                "Температура должна быть больше нуля"
            )

        if rng is None:
            rng = random.Random(SEED)

        result = [start]

        for _ in range(length - 1):
            prev = result[-1]
            row = self.bigrams.get(prev, {})

            weights = [
                (row.get(word, 0) + self.alpha)
                ** (1 / temperature)
                for word in self.vocab
            ]

            next_word = rng.choices(
                self.vocab,
                weights=weights,
                k=1
            )[0]

            result.append(next_word)

        return " ".join(result)

    def logprob(self, words):
        return sum(
            math.log(self.prob(prev, word))
            for prev, word in zip(words, words[1:])
        )

    def perplexity(self, words):
        n = len(words) - 1

        if n <= 0:
            raise ValueError("Недостаточно слов")

        return math.exp(-self.logprob(words) / n)


# Токенизатор BPE
class BPETokenizer:

    def __init__(self):
        self.merges = []
        self.ranks = {}
        self.vocab = set()

    # Объединение соседних символов
    @staticmethod
    def merge_pair(symbols, pair):
        result = []
        i = 0

        while i < len(symbols):
            if (
                i + 1 < len(symbols)
                and (symbols[i], symbols[i + 1]) == pair
            ):
                result.append(
                    symbols[i] + symbols[i + 1]
                )
                i += 2
            else:
                result.append(symbols[i])
                i += 1

        return tuple(result)

    # Обучение токенизатора
    def fit(self, word_counts, num_merges=1500,
            min_freq=5):

        self.merges = []
        self.ranks = {}

        # Начальный словарь символов
        self.vocab = {
            char
            for word in word_counts
            for char in word
        }
        self.vocab.add("</w>")

        # Исключение редких слов из обучения
        frequencies = {
            word: count
            for word, count in word_counts.items()
            if count >= min_freq
        }

        word_symbols = {
            word: tuple(word) + ("</w>",)
            for word in frequencies
        }

        pair_counts = Counter()
        pair_words = defaultdict(set)

        # Первоначальный подсчет пар символов
        for word, symbols in word_symbols.items():
            pairs = Counter(
                zip(symbols, symbols[1:])
            )

            for pair, count in pairs.items():
                pair_counts[pair] += (
                    count * frequencies[word]
                )
                pair_words[pair].add(word)

        # Последовательное обучение BPE
        for step in range(num_merges):

            if not pair_counts:
                raise RuntimeError(
                    "Недостаточно пар для обучения BPE"
                )

            # Выбор наиболее частой пары
            best = max(
                pair_counts,
                key=lambda p: (pair_counts[p], p)
            )

            self.merges.append(best)
            self.ranks[best] = step
            self.vocab.add(best[0] + best[1])

            # Обновляем только затронутые слова
            affected = list(pair_words[best])

            for word in affected:
                old = word_symbols[word]
                frequency = frequencies[word]

                old_pairs = Counter(
                    zip(old, old[1:])
                )

                for pair, count in old_pairs.items():
                    pair_counts[pair] -= (
                        count * frequency
                    )
                    pair_words[pair].discard(word)

                    if pair_counts[pair] == 0:
                        del pair_counts[pair]

                new = self.merge_pair(old, best)
                word_symbols[word] = new

                new_pairs = Counter(
                    zip(new, new[1:])
                )

                for pair, count in new_pairs.items():
                    pair_counts[pair] += (
                        count * frequency
                    )
                    pair_words[pair].add(word)

            if (step + 1) % 100 == 0:
                print(
                    f"BPE: {step + 1}/{num_merges}"
                )

    # Токенизация слова по рангам слияний
    def encode(self, word):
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

        return symbols

    # Статистика токенизации всего корпуса
    def statistics(self, word_counts):
        words = sum(word_counts.values())

        chars = sum(
            len(word) * count
            for word, count in word_counts.items()
        )

        tokens = sum(
            len(self.encode(word)) * count
            for word, count in word_counts.items()
        )

        return {
            "chars": chars,
            "words": words,
            "tokens_bpe": tokens,
            "tokens_per_word": tokens / words,
            "compression_vs_chars": chars / tokens
        }


# Сохранение результатов в JSON
def save_json(filename, data):
    output = ARTIFACTS / filename

    output.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nРезультаты сохранены в:", output)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fast",
        action="store_true",
        help="быстрый режим для CI"
    )
    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)

    # 1. Подготовка корпуса
    words = load_corpus()

    split = int(len(words) * 0.9)
    train_words = words[:split]
    val_words = words[split:]

    counts = Counter(train_words)
    all_counts = Counter(words)

    print("Всего слов:", len(words))
    print("Обучающая выборка:", len(train_words))
    print("Проверочная выборка:", len(val_words))
    print("Размер словаря:", len(counts))

    top20 = all_counts.most_common(20)

    print("\n20 самых частых слов:")

    for word, count in top20:
        print(f"{word}: {count}")

    # 2. Обучение биграммной модели
    model = BigramModel(alpha=0.01)
    model.fit(train_words)

    print("\nБиграммная модель обучена.")

    # 3. Генерация текста
    generation = []
    rng = random.Random(SEED)

    print("\nГенерация текста:")

    for temperature in [0.5, 1.0, 2.0]:
        for start in ["князь", "она"]:

            text = model.generate(
                start=start,
                length=30,
                temperature=temperature,
                rng=rng
            )

            generation.append({
                "temperature": temperature,
                "start": start,
                "text": text
            })

            print(f"\nТемпература: {temperature}")
            print(f"Начальное слово: {start}")
            print(text)

    # 4. Правдоподобие текста
    sentence = val_words[:12]
    shuffled = sentence.copy()

    random.Random(SEED).shuffle(shuffled)

    logprob_sentence = model.logprob(sentence)
    logprob_shuffled = model.logprob(shuffled)

    unseen_pairs = sum(
        model.bigrams.get(prev, {}).get(word, 0) == 0
        for prev, word in zip(
            sentence, sentence[1:]
        )
    )

    print("\nПравдоподобие текста:")
    print("Исходный текст:", " ".join(sentence))
    print("Перемешанный текст:", " ".join(shuffled))
    print("Log P исходного:", round(logprob_sentence, 2))
    print("Log P перемешанного:", round(logprob_shuffled, 2))
    print("Неизвестных биграмм:", unseen_pairs)

    # 5. Расчет перплексии
    perplexity = {}

    print("\nПерплексия:")

    for alpha in [1, 0.1, 0.01]:
        model.alpha = alpha
        value = model.perplexity(val_words)

        perplexity[str(alpha)] = value

        print(f"Alpha = {alpha}: {value:.2f}")

    bigram_results = {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(counts),
        "top20": top20,
        "perplexity": perplexity,
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": 0.01,
            "logprob_sentence": logprob_sentence,
            "logprob_shuffled": logprob_shuffled,
            "unseen_pairs_in_sentence": unseen_pairs
        },
        "generation": generation
    }

    save_json("bigram.json", bigram_results)

    # 6. Обучение токенизатора BPE
    num_merges = 200 if args.fast else 1500

    print("\nОбучение токенизатора BPE...")
    print("Количество слияний:", num_merges)

    tokenizer = BPETokenizer()

    tokenizer.fit(
        all_counts,
        num_merges=num_merges,
        min_freq=5
    )

    stats = tokenizer.statistics(all_counts)

    example_words = [
        "наполеон",
        "андрей",
        "сказала",
        "неудовольствие",
        "лошадь"
    ]

    examples = {
        word: tokenizer.encode(word)
        for word in example_words
    }

    print("\nСтатистика BPE:")
    print("Размер словаря:", len(tokenizer.vocab))
    print("Количество символов:", stats["chars"])
    print("Количество слов:", stats["words"])
    print("Количество токенов:", stats["tokens_bpe"])

    print(
        "Токенов на слово:",
        round(stats["tokens_per_word"], 3)
    )

    print(
        "Степень сжатия:",
        round(stats["compression_vs_chars"], 3)
    )

    print("\nПримеры токенизации:")

    for word, tokens in examples.items():
        print(f"{word}: {tokens}")

    bpe_results = {
        "num_merges": len(tokenizer.merges),
        "vocab_size": len(tokenizer.vocab),
        "merges": tokenizer.merges,
        "stats": stats,
        "examples": examples
    }

    save_json("bpe.json", bpe_results)

    print("\nЛабораторная работа №1 завершена.")


if __name__ == "__main__":
    main()
