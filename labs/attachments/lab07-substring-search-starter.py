#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-07 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import statistics
import time

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сложность: худший случай O((n - m + 1) * m), напр. T = a^n, P = a^m;
    на случайном тексте над алфавитом размера σ в среднем
    ≈ n * σ / (σ - 1) сравнений (т. е. ~2n при σ = 2).
    Память O(1) (не считая списка ответов).
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    occurrences: list[int] = []
    comparisons = 0
    for s in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[s + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(s)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Сложность построения O(m): переменная k на каждой итерации внешнего
    цикла растёт не более чем на 1, а каждая итерация while её уменьшает;
    значит, суммарное число уменьшений не превосходит m (амортизация).
    """
    m = len(pattern)
    pi = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = pi[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        pi[i] = k
    return pi

def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта.

    Сложность O(n + m) в худшем случае: указатель по тексту не возвращается
    назад, число сравнений на этапе поиска ≤ 2n. Память O(m) под pi.
    После найденного вхождения продолжаем с q = pi[m-1] — перекрывающиеся
    вхождения не теряются.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    pi = prefix_function(pattern)
    occurrences: list[int] = []
    comparisons = 0
    q = 0
    for i in range(n):
        while True:
            comparisons += 1
            if text[i] == pattern[q]:
                q += 1
                break
            if q == 0:
                break
            q = pi[q - 1]
        if q == m:
            occurrences.append(i - m + 1)
            q = pi[q - 1]
    return occurrences, comparisons


def rabin_karp_detailed(
    text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007
) -> tuple[list[int], int, int, int]:
    """Рабин–Карп с расширенной статистикой.

    Возвращает (occurrences, char_comparisons, hash_hits, spurious_hits),
    где hash_hits — число окон с совпавшим хешем, spurious_hits — из них
    ложные срабатывания (коллизии, отсеянные посимвольной проверкой).
    Символы кодируются через ord(), поэтому работает с любым Юникодом.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0, 0, 0
    high = pow(base, m - 1, mod)
    p_hash = 0
    w_hash = 0
    for j in range(m):
        p_hash = (p_hash * base + ord(pattern[j])) % mod
        w_hash = (w_hash * base + ord(text[j])) % mod

    occurrences: list[int] = []
    comparisons = 0
    hash_hits = 0
    spurious = 0
    for s in range(n - m + 1):
        if w_hash == p_hash:
            hash_hits += 1
            j = 0
            while j < m:
                comparisons += 1
                if text[s + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(s)
            else:
                spurious += 1
        if s < n - m:
            w_hash = (w_hash - ord(text[s]) * high) % mod
            w_hash = (w_hash * base + ord(text[s + m])) % mod
    return occurrences, comparisons, hash_hits, spurious


def rabin_karp_search(
    text: str, pattern: str, base: int = 256, mod: int = 1_000_000_007
) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей выполняется посимвольная проверка окна.
    Сложность: в среднем O(n + m + k*m) (k — число вхождений; коллизии
    при mod ~ 1e9 случаются с вероятностью ~ n/mod); худший случай
    O(n*m) — когда хеш совпадает почти в каждом окне (T = a^n, P = a^m
    или злонамеренно подобранные коллизии).
    """
    occ, comparisons, _, _ = rabin_karp_detailed(text, pattern, base, mod)
    return occ, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Один проход, O(m) времени и памяти.
    """
    return {ch: i for i, ch in enumerate(pattern)}


def good_suffix_table(pattern: str) -> list[int]:
    """Таблица сдвигов по эвристике хорошего суффикса (сильный вариант).

    shift[j] — безопасный сдвиг, если несовпадение произошло в позиции
    j - 1, т. е. суффикс pattern[j:] уже совпал; shift[0] — сдвиг после
    полного вхождения (= m - длина наибольшей грани, что сохраняет
    перекрывающиеся вхождения). Построение за O(m) через массив border.
    """
    m = len(pattern)
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    # случай 1: совпавший суффикс встречается в шаблоне ещё раз,
    # причём перед ним стоит другой символ
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j
    # случай 2: только часть совпавшего суффикса является префиксом шаблона
    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]
    return shift


def boyer_moore_search(
    text: str, pattern: str, use_good_suffix: bool = True
) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг — максимум из
    эвристик плохого символа и (по умолчанию) хорошего суффикса, не менее 1.

    Сложность: в среднем сублинейная, ≈ n/m сравнений при большом
    алфавите (сдвиг на длину шаблона при отсутствии символа в P);
    худший случай O(n*m) (T = a^n, P = a^m — каждое вхождение проверяется
    целиком; линейную оценку даёт только модификация Галила).
    Препроцессинг O(m + σ_P), где σ_P — число различных символов шаблона.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    last = bad_char_table(pattern)
    good = good_suffix_table(pattern) if use_good_suffix else None
    occurrences: list[int] = []
    comparisons = 0
    s = 0
    while s <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[s + j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(s)
            s += good[0] if good is not None else 1
        else:
            bc_shift = j - last.get(text[s + j], -1)
            gs_shift = good[j + 1] if good is not None else 1
            s += max(bc_shift, gs_shift, 1)
    return occurrences, comparisons


def boyer_moore_bc_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Бойер–Мур только с эвристикой плохого символа (базовое требование)."""
    return boyer_moore_search(text, pattern, use_good_suffix=False)


ALGORITHMS = [
    ("наивный", naive_search),
    ("КМП", kmp_search),
    ("Рабин–Карп", rabin_karp_search),
    ("БМ (плохой символ)", boyer_moore_bc_search),
    ("БМ (полный)", boyer_moore_search),
]


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def _prefix_function_bruteforce(pattern: str) -> list[int]:
    """Определение pi «в лоб» за O(m^3) — для проверки быстрой версии."""
    pi = []
    for i in range(len(pattern)):
        sub = pattern[: i + 1]
        best = 0
        for k in range(1, len(sub)):
            if sub[:k] == sub[-k:]:
                best = k
        pi.append(best)
    return pi


def self_check() -> dict[str, int]:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном.

    Возвращает сводку проверок для отчёта.
    """
    summary: dict[str, int] = {}

    # эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    # префикс-функция: классические примеры + сверка с определением
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    assert prefix_function("") == []
    rng = random.Random(0)
    for _ in range(500):
        p = "".join(rng.choice("ab") for _ in range(rng.randint(1, 12)))
        assert prefix_function(p) == _prefix_function_bruteforce(p), p
    summary["prefix_function_random"] = 500

    # таблица плохого символа — последнее вхождение
    assert bad_char_table("abcab") == {"a": 3, "b": 4, "c": 2}

    algorithms = [f for _, f in ALGORITHMS]
    edge_cases = [
        ("aaaa", "aa", [0, 1, 2], "перекрывающиеся вхождения теряются"),
        ("abc", "abc", [0], "шаблон, равный тексту"),
        ("abc", "abcd", [], "шаблон длиннее текста"),
        ("", "a", [], "пустой текст"),
        ("abc", "", [], "пустой шаблон (инвариант заготовки)"),
        ("abababa", "aba", [0, 2, 4], "перекрытия с периодом 2"),
        ("aaaaa", "a", [0, 1, 2, 3, 4], "шаблон из одного символа"),
        ("xyzabc", "abc", [3], "вхождение в самом конце"),
        ("abcxyz", "abc", [0], "вхождение в самом начале"),
        ("абвабв ёж", "абв", [0, 3], "кириллица (Юникод)"),
        ("a😀b😀😀", "😀", [1, 3, 4], "символы вне BMP"),
        ("ABCabc", "abc", [3], "регистр различается"),
    ]
    for search in algorithms:
        name = search.__name__
        for text, pattern, expected, msg in edge_cases:
            occ, cmp_ = search(text, pattern)
            assert occ == expected, f"{name}: {msg}: {occ} != {expected}"
            assert cmp_ >= 0
        # инвариант: пустой шаблон — 0 сравнений
        assert search("abc", "") == ([], 0)
    summary["edge_cases"] = len(edge_cases) * len(algorithms)

    # сверка с эталоном на случайных строках над малым алфавитом:
    # короткий алфавит провоцирует и перекрытия, и коллизии хешей
    rng = random.Random(0)
    checks = 0
    for alphabet in ("ab", "abc", "acgt", "abcdefghij"):
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80)))
            pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 7)))
            expected = reference_occurrences(text, pattern)
            for search in algorithms:
                occ, comparisons = search(text, pattern)
                assert occ == expected, (
                    f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                    f"получено {occ}, ожидалось {expected}"
                )
                assert comparisons >= 0
                checks += 1
    summary["random_vs_reference"] = checks

    # инвариант: число сравнений наивного алгоритма не меньше n - m + 1
    # (каждое окно проверяется хотя бы одним сравнением), КМП — ≤ 2n
    rng = random.Random(1)
    for _ in range(200):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(10, 200)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 8)))
        if len(pattern) > len(text):
            continue
        _, c_naive = naive_search(text, pattern)
        _, c_kmp = kmp_search(text, pattern)
        assert c_naive >= len(text) - len(pattern) + 1
        assert c_kmp <= 2 * len(text)

    # Рабин–Карп: принудительные коллизии (очень маленький модуль).
    # Без посимвольной проверки такие окна дали бы ложные вхождения.
    rng = random.Random(2)
    spurious_total = 0
    for _ in range(300):
        text = "".join(rng.choice("abcd") for _ in range(rng.randint(5, 100)))
        pattern = "".join(rng.choice("abcd") for _ in range(rng.randint(2, 6)))
        expected = reference_occurrences(text, pattern)
        occ, _, _, spurious = rabin_karp_detailed(text, pattern, base=256, mod=7)
        assert occ == expected
        spurious_total += spurious
    assert spurious_total > 0, "тест должен реально вызывать коллизии"
    summary["rk_forced_spurious_hits"] = spurious_total

    # конкретная коллизия: при base=256, mod=255 хеш = сумма кодов mod 255,
    # поэтому любые перестановки символов коллидируют ("ab" vs "ba")
    occ, cmp_, hits, spurious = rabin_karp_detailed("abba", "ab", 256, 255)
    assert occ == [0] and hits == 2 and spurious == 1 and cmp_ == 3
    summary["rk_explicit_collision"] = 1

    print("self_check: OK", summary)
    return summary

# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def make_degenerate_text(_rng: random.Random, length: int) -> str:
    """Вырожденный текст a^n — иллюстрация худших случаев (доп. сценарий)."""
    return "a" * length


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> list[dict]:
    """Замеры по всем типам текста, длинам шаблона и алгоритмам."""
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
        "вырожденный (a^n)": make_degenerate_text(rng, TEXT_SIZE),
    }
    rows: list[dict] = []
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            # шаблон берём из самого текста (вхождение гарантировано)
            # и дополнительно вставляем ещё несколько копий
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start : start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            expected = reference_occurrences(sample, pattern)
            _, _, rk_hits, rk_spurious = rabin_karp_detailed(sample, pattern)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in ALGORITHMS:
                occurrences, comparisons = search(sample, pattern)
                assert occurrences == expected, f"{name}: расхождение с эталоном"
                t = bench(search, sample, pattern)
                row = {
                    "text": text_name,
                    "m": m,
                    "algorithm": name,
                    "occurrences": len(occurrences),
                    "comparisons": comparisons,
                    "cmp_per_char": comparisons / len(sample),
                    "time_s": t,
                }
                if name == "Рабин–Карп":
                    row["rk_hash_hits"] = rk_hits
                    row["rk_spurious"] = rk_spurious
                rows.append(row)
                print(
                    f"  {name:<20} вхождений = {len(occurrences):>6}  "
                    f"сравнений = {comparisons:>9} "
                    f"({comparisons / len(sample):5.2f}/симв)  t = {t:.4f} c"
                )
            print(
                f"  Рабин–Карп: совпадений хеша = {rk_hits}, "
                f"ложных срабатываний = {rk_spurious}"
            )
    return rows


# ---------------------------------------------------------------------------
# 4. Сведение результатов: CSV, markdown-таблицы, графики
# ---------------------------------------------------------------------------


def save_csv(rows: list[dict], path: str) -> None:
    """Сохранить «сырые» результаты замеров."""
    fields = [
        "text", "m", "algorithm", "occurrences", "comparisons",
        "cmp_per_char", "time_s", "rk_hash_hits", "rk_spurious",
    ]  # fmt: skip
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_tables(rows: list[dict]) -> str:
    """Таблицы «алгоритм × длина шаблона» для каждого типа текста."""
    out = []
    algos = [name for name, _ in ALGORITHMS]
    for text_name in dict.fromkeys(r["text"] for r in rows):
        sub = [r for r in rows if r["text"] == text_name]
        occ = {r["m"]: r["occurrences"] for r in sub}
        out.append(f"#### {text_name}\n")
        head = " | ".join(f"m = {m}" for m in PATTERN_LENGTHS)
        out.append("Число сравнений символов (в скобках — на 1 символ текста):\n")
        out.append(f"| Алгоритм | {head} |")
        out.append("|---" * (len(PATTERN_LENGTHS) + 1) + "|")
        for a in algos:
            cells = []
            for m in PATTERN_LENGTHS:
                r = next(x for x in sub if x["algorithm"] == a and x["m"] == m)
                cells.append(f"{r['comparisons']:,} ({r['cmp_per_char']:.2f})")
            out.append(f"| {a} | " + " | ".join(cells) + " |")
        occ_line = ", ".join(f"m = {m}: {occ[m]}" for m in PATTERN_LENGTHS)
        out.append(f"\nНайдено вхождений: {occ_line}.\n")
        out.append("Время, мс (медиана из 5 после прогрева):\n")
        out.append(f"| Алгоритм | {head} |")
        out.append("|---" * (len(PATTERN_LENGTHS) + 1) + "|")
        for a in algos:
            cells = []
            for m in PATTERN_LENGTHS:
                r = next(x for x in sub if x["algorithm"] == a and x["m"] == m)
                cells.append(f"{r['time_s'] * 1000:.1f}")
            out.append(f"| {a} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def make_plots(rows: list[dict], out_dir: str) -> list[str]:
    """Графики: сравнения/символ и время от длины шаблона (лог. шкала)."""
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    markers = ["o", "s", "^", "v", "D"]
    text_names = list(dict.fromkeys(r["text"] for r in rows))
    paths = []
    for metric, ylabel, fname in (
        ("cmp_per_char", "сравнений на символ текста", "comparisons.png"),
        ("time_s", "время, мс (медиана)", "time.png"),
    ):
        fig, axes = plt.subplots(1, len(text_names), figsize=(15, 4.6))
        for ax, text_name in zip(axes, text_names):
            for (name, _), col, mk in zip(ALGORITHMS, colors, markers):
                ys = []
                for m in PATTERN_LENGTHS:
                    r = next(
                        x
                        for x in rows
                        if x["text"] == text_name
                        and x["algorithm"] == name
                        and x["m"] == m
                    )
                    val = r[metric] * (1000 if metric == "time_s" else 1)
                    ys.append(val)
                ax.plot(PATTERN_LENGTHS, ys, marker=mk, color=col, label=name)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(PATTERN_LENGTHS)
            ax.set_xticklabels([str(m) for m in PATTERN_LENGTHS])
            ax.set_title(text_name)
            ax.set_xlabel("длина шаблона m")
            ax.grid(True, which="both", alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    """Точка входа: самопроверка, бенчмарк, сохранение результатов."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    ap.add_argument("--out", default="results", help="каталог для результатов")
    ap.add_argument("--no-plots", action="store_true", help="не строить графики")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    print(f"Вариант {args.variant}, seed = {seed}")
    self_check()
    rows = run_benchmarks(seed)
    os.makedirs(args.out, exist_ok=True)
    save_csv(rows, os.path.join(args.out, "results.csv"))
    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown_tables(rows))
    if not args.no_plots:
        make_plots(rows, args.out)
    print(f"\nРезультаты сохранены в {args.out}/")


if __name__ == "__main__":
    main()