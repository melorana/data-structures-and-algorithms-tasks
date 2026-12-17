#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-08 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab08-hash-table-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import string
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod (схема Горнера)."""
    h = 0
    for ch in key:
        h = (h * P + ord(ch)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа."""
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение) (отдельные цепочки).

    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
      2) сумма длин всех цепочек равна len(таблицы);
      3) ключи внутри таблицы не повторяются.
    """

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash — нужно в эксперименте,
        # где коэффициент загрузки задаётся вручную
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение. Средняя сложность O(1 + α),
        амортизированно O(1) с учётом rehash при α ≤ 0,75."""
        bucket = self._buckets[self._bucket_index(key)]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        for k, v in self._buckets[self._bucket_index(key)]:
            if k == key:
                return v
        return default

    def delete(self, key: str) -> None:
        bucket = self._buckets[self._bucket_index(key)]
        for i, (k, _v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары."""
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for k, v in bucket:
                self._buckets[self._bucket_index(k)].append((k, v))

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы (см. docstring HashTable)."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, \
                f"ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), \
        "сумма длин цепочек не равна размеру таблицы"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def _compare_with_dict(table: HashTable, rng: random.Random, keys: list[str],
                       n_ops: int = 2000) -> None:
    etalon: dict = {}
    for _ in range(n_ops):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            table.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert table.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            table.delete(key)
            del etalon[key]
        assert len(table) == len(etalon)
    check_invariants(table)
    for k, v in etalon.items():
        assert table.get(k) == v


def self_check(seed: int = 0) -> None:
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None
    t.put("a", 1)
    t.put("a", 2)
    assert len(t) == 1 and t.get("a") == 2
    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass
    t.put("", 5)  # граничный случай: пустой ключ (bad_hash и poly_hash)
    assert t.get("") == 5
    t.delete("")
    assert HashTable(hash_fn=bad_hash).get("") is None

    # rehash
    t = HashTable()
    rng = random.Random(seed)
    for key in random_keys(rng, 100):
        t.put(key, 0)
    assert len(t) == 100 and t.load_factor <= t._max_load_factor
    assert len(t._buckets) > HashTable.INITIAL_CAPACITY
    check_invariants(t)

    # сверка с dict: обе хеш-функции, разные начальные ёмкости
    for fn in (poly_hash, bad_hash):
        for cap in (1, 8, 64):
            _compare_with_dict(HashTable(capacity=cap, hash_fn=fn), rng,
                               random_keys(rng, 40))
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, n_keys: int = 2000, capacity: int = 512,
                            out: str = "hist_chains.png") -> None:
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, fn) in zip(axes, [("poly_hash", poly_hash), ("bad_hash", bad_hash)]):
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        print(f"{name}: max цепочка = {max(lengths)}, "
              f"пустых бакетов = {lengths.count(0)} из {capacity}, "
              f"α = {table.load_factor:.2f}")
        ax.hist(lengths, bins=range(0, max(lengths) + 2), edgecolor="black",
                align="left")
        ax.set_title(f"{name}: n={n_keys}, бакетов={capacity}")
        ax.set_xlabel("длина цепочки")
        ax.set_ylabel("число бакетов")
        if name == "bad_hash":
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096  # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000  # число операций get в одном замере
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int, out: str = "bench_alpha.png") -> None:
    rng = random.Random(seed)
    res = {"get_t": [], "get_d": [], "put_t": [], "put_d": []}
    print("\nсреднее время операций, мкс/операция:")
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        def fill_table() -> None:
            t = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
            for key in keys:
                t.put(key, 0)

        def fill_dict() -> None:
            d = {}
            for key in keys:
                d[key] = 0

        res["get_t"].append(bench(probe_table) / N_PROBES * 1e6)
        res["get_d"].append(bench(probe_dict) / N_PROBES * 1e6)
        res["put_t"].append(bench(fill_table) / n * 1e6)
        res["put_d"].append(bench(fill_dict) / n * 1e6)
        print(f"  α={alpha:>4}  get: HashTable={res['get_t'][-1]:7.3f} "
              f"dict={res['get_d'][-1]:7.3f} | put: HashTable={res['put_t'][-1]:7.3f} "
              f"dict={res['put_d'][-1]:7.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, op in zip(axes, ("get", "put")):
        ax.plot(ALPHAS, res[f"{op}_t"], "o-", label="HashTable (цепочки)")
        ax.plot(ALPHAS, res[f"{op}_d"], "s--", label="dict")
        ax.set_title(f"{op}: время от α (медиана из {REPEATS})")
        ax.set_xlabel("коэффициент загрузки α")
        ax.set_ylabel("мкс/операция")
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    chain_length_experiment(seed)
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
