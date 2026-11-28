
"""Работа 1 заочного отделения.
Задание: part-time/assignments/01/README.md.

Запуск: python pt01/run.py
Для CI: python pt01/run.py --fast
Артефакты записываются в pt01/artifacts/.
"""

import argparse
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/"
    "word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)


def load_corpus():
    """Загрузка и предварительная обработка текста."""
    if not CORPUS.exists():
        print("Скачивание корпуса...")
        urlretrieve(CORPUS_URL, CORPUS)
        print("Корпус скачан.")

    text = CORPUS.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")

    words = re.findall(r"[а-я]+(?:-[а-я]+)*", text)

    return words


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true",
                    help="быстрый режим для CI")
    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)

    # Загрузка корпуса
    words = load_corpus()

    # Разделение корпуса на обучение и проверку
    split = int(len(words) * 0.9)
    train_words = words[:split]
    val_words = words[split:]

    # Подсчет частот слов
    counts = Counter(train_words)

    print("Всего слов:", len(words))
    print("Обучающая выборка:", len(train_words))
    print("Проверочная выборка:", len(val_words))
    print("Размер словаря:", len(counts))

    print("\n20 самых частых слов:")

    for word, count in counts.most_common(20):
        print(f"{word}: {count}")


if __name__ == "__main__":
    main()
