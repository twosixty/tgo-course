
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

    # Обучение модели
    def fit(self, words):
        self.unigrams = Counter(words)
        self.bigrams = defaultdict(Counter)
        self.context_counts = Counter()

        self.vocab = sorted(self.unigrams)
        self.vocab_size = len(self.vocab) + 1

        for prev, word in zip(words, words[1:]):
            self.bigrams[prev][word] += 1
            self.context_counts[prev] += 1

    # Вероятность следующего слова
    def prob(self, prev, word):
        count = self.bigrams.get(prev, {}).get(word, 0)

        numerator = count + self.alpha
        denominator = (
            self.context_counts[prev]
            + self.alpha * self.vocab_size
        )

        return numerator / denominator

    # Генерация текста с температурой
    def generate(self, start, length=30, temperature=1.0,
                 rng=None):

        if temperature <= 0:
            raise ValueError("Температура должна быть больше нуля")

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

    # Логарифм вероятности текста
    def logprob(self, words):
        return sum(
            math.log(self.prob(prev, word))
            for prev, word in zip(words, words[1:])
        )

    # Расчет перплексии
    def perplexity(self, words):
        n = len(words) - 1

        if n <= 0:
            raise ValueError("Недостаточно слов")

        return math.exp(-self.logprob(words) / n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true",
                    help="быстрый режим для CI")
    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)

    # 1. Подготовка корпуса
    words = load_corpus()

    split = int(len(words) * 0.9)
    train_words = words[:split]
    val_words = words[split:]

    counts = Counter(train_words)

    print("Всего слов:", len(words))
    print("Обучающая выборка:", len(train_words))
    print("Проверочная выборка:", len(val_words))
    print("Размер словаря:", len(counts))

    top20 = counts.most_common(20)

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
        for prev, word in zip(sentence, sentence[1:])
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

    # Сохранение результатов
    results = {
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

    output = ARTIFACTS / "bigram.json"

    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nРезультаты сохранены в:", output)


if __name__ == "__main__":
    main()
