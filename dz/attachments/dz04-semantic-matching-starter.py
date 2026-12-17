#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск:  python dz04-semantic-matching-starter.py --variant N
Данные:  python scripts/generate_data.py --variant N --only embeddings
         (из корня репозитория). Для отладки заготовка использует встроенный
         генератор кластерных псевдо-эмбеддингов с тем же seed; итоговые
         замеры и recall@k в отчёте — на данных своего варианта.
"""
from __future__ import annotations

import argparse
import heapq
import math
import random
import statistics
import time

Vector = list[float]

# ---------------------------------------------------------------------------
# 0. Параметры и отладочные данные: кластерные псевдо-эмбеддинги «профессий»
# ---------------------------------------------------------------------------

DIM = 24                 # размерность векторов (в данных варианта: 16–32)
N_CLUSTERS = 8           # число кластеров-«профессий»
K = 10                   # k ближайших вакансий для каждого резюме
M_BITS = [4, 8, 12, 16]  # число гиперплоскостей (бит подписи) для сравнения
REPEATS = 5              # повторов на замер (методика — docs/reproducibility.md)


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM,
                           n_clusters: int = N_CLUSTERS) -> list[Vector]:
    """Отладочные псевдо-эмбеддинги: центр случайной «профессии» + гауссов шум."""
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_clusters)]
    vectors: list[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
#    (векторные операции можно ускорить numpy, логика поиска — собственная)
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов. Сложность: O(d)."""
    dot = 0.0
    nu = 0.0
    nv = 0.0
    for x, y in zip(u, v):
        dot += x * y
        nu += x * x
        nv += y * y
    return dot / (math.sqrt(nu) * math.sqrt(nv))


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов base.

    Порядок — по убыванию косинуса; при равенстве — меньший индекс.
    Если k больше размера базы — возвращаются все индексы.
    Сложность: O(N*d) на косинусы + O(N log k) на отбор через кучу
    (норма запроса считается один раз; итого O(N*d) при k << N).
    """
    if k <= 0 or not base:
        return []
    nq = math.sqrt(sum(x * x for x in query))
    # Ключ (-cos, i): меньшее значение ключа = лучше; куча из k лучших.
    scored = []
    for i, v in enumerate(base):
        dot = 0.0
        nv = 0.0
        for x, y in zip(query, v):
            dot += x * y
            nv += y * y
        scored.append((-dot / (nq * math.sqrt(nv)), i))
    return [i for _, i in heapq.nsmallest(k, scored)]


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
#    + собственная хеш-таблица бакетов (по образцу ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m нормалей гиперплоскостей с гауссовыми координатами."""
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """Подпись из m бит: бит i = 1, если <v, plane_i> >= 0. Сложность: O(m*d)."""
    sig = 0
    for i, p in enumerate(planes):
        dot = 0.0
        for x, y in zip(v, p):
            dot += x * y
        if dot >= 0.0:
            sig |= 1 << i
    return sig


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов», метод цепочек (по ЛР 8)."""

    def __init__(self, n_slots: int = 1024) -> None:
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        """Хеш-функция: остаток от деления. Сложность: O(1)."""
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс в бакет подписи.

        Сложность: O(1 + α), где α — средняя длина цепочки (в среднем O(1)).
        """
        chain = self._slots[self._slot_index(signature)]
        for sig, ids in chain:
            if sig == signature:
                ids.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        """Индексы бакета подписи; пустой список, если бакета нет. O(1 + α)."""
        for sig, ids in self._slots[self._slot_index(signature)]:
            if sig == signature:
                return list(ids)
        return []

    def bucket_sizes(self) -> list[int]:
        """Размеры всех непустых бакетов (для анализа)."""
        return [len(ids) for chain in self._slots for _, ids in chain]


def lsh_top_k(query: Vector, base: list[Vector], k: int,
              planes: list[Vector], table: BucketHashTable) -> list[int]:
    """Кандидаты — бакет подписи запроса, затем точный отбор среди них.

    Сложность запроса: O(m*d) на подпись + O(B*d) на кандидатов,
    где B — размер бакета; при равномерном распределении E[B] ≈ N / 2^m.
    """
    candidates = table.get(lsh_signature(query, planes))
    if not candidates:
        return []
    sub = [base[j] for j in candidates]
    # candidates возрастают по индексу => тай-брейк по позиции совпадает с исходным
    return [candidates[i] for i in exact_top_k(query, sub, k)]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """|пересечение| / |точный ответ|."""
    if not exact_ids:
        return 1.0
    return len(set(exact_ids) & set(approx_ids)) / len(exact_ids)


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0,
                        abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]
    assert exact_top_k([1.0, 0.0], [[1.0, 0.0], [2.0, 0.0]], 2) == [0, 1]  # ничья

    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5

    # Инварианты LSH: ответ — подмножество базы, без дубликатов, не длиннее k;
    # при m = 0 (одна подпись у всех) LSH вырождается в точный поиск.
    rng = random.Random(5)
    base = make_clustered_vectors(rng, 300, dim=8, n_clusters=4)
    q = make_clustered_vectors(rng, 20, dim=8, n_clusters=4)
    planes0: list[Vector] = []
    t0 = BucketHashTable()
    for j, v in enumerate(base):
        t0.add(lsh_signature(v, planes0), j)
    planes8 = random_hyperplanes(8, 8, rng)
    t8 = BucketHashTable()
    for j, v in enumerate(base):
        t8.add(lsh_signature(v, planes8), j)
    for x in q:
        assert lsh_top_k(x, base, 5, planes0, t0) == exact_top_k(x, base, 5)
        res = lsh_top_k(x, base, 5, planes8, t8)
        assert len(res) == len(set(res)) <= 5 and all(0 <= i < 300 for i in res)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
#    (методика бенчмаркинга — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    # Общие центры «профессий» для резюме и вакансий: один вызов генератора,
    # затем разбиение на базу и запросы (раздельные вызовы дают разные центры).
    pool = make_clustered_vectors(rng, 5_100)
    vacancies, resumes = pool[:5_000], pool[5_000:]

    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    print(f"линейный скан:  t = {t_exact * 1e3:8.3f} мс/запрос   recall@{K} = 1.000")

    for m in M_BITS:
        planes = random_hyperplanes(m, DIM, rng)
        t_build0 = time.perf_counter()
        table = BucketHashTable()
        for j, v in enumerate(vacancies):
            table.add(lsh_signature(v, planes), j)
        t_build = time.perf_counter() - t_build0
        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes)
        answers = [lsh_top_k(q, vacancies, K, planes, table) for q in resumes]
        recall = statistics.fmean(
            recall_at_k(exact_answers[i], a) for i, a in enumerate(answers))
        empty = sum(1 for a in answers if not a)
        cand = statistics.fmean(
            len(table.get(lsh_signature(q, planes))) for q in resumes)
        sizes = table.bucket_sizes()
        print(f"LSH  m = {m:>2}:    t = {t_lsh * 1e3:8.3f} мс/запрос   "
              f"recall@{K} = {recall:.3f}   speedup = {t_exact / t_lsh:6.1f}x   "
              f"cand = {cand:7.1f}   buckets = {len(sizes)}   "
              f"build = {t_build * 1e3:6.1f} мс   empty = {empty}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_experiment(seed)


if __name__ == "__main__":
    main()
