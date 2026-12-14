# ECDSA-research: Орбитальные инварианты, GLV-BSGS и Bounded Kangaroo на `secp256k1`

> **Scope:** все алгебраические и GLV-результаты относятся к кривым с инвариантом $j = 0$ — в частности **`secp256k1`** ($y^2 = x^3 + 7$ над $\mathbb{F}_p$, $\operatorname{End}(E) = \mathbb{Z}[\omega]$, эндоморфизм порядка 3 $\phi(x,y) = (\beta x, y)$). На случайных кривых ($j \neq 0$) действия $C_6$ и GLV-орбиты нет.

Исследовательский репозиторий по алгебраической структуре орбит эндоморфизма $\phi$ на `secp256k1`, границам сжимаемости и энтропии таблиц отпечатков, а также высокопроизводительным C++-стендам для ограниченного ECDLP: **сегментированного GLV-BSGS (`eng_bsgs`)** и **многопоточного Pollard/GPR Kangaroo (`kangaroo_benchmark`)**.

---

## Что здесь нового (и что уже было в литературе)

Если не углубляться в отчёты из `docs/`, главная суть работы и граница новизны укладываются в три тезиса и таблицу ниже.

1. **Авторская конструкция кросс-отношения $\Lambda(P)$ на орбите $C_6$:**

   $$
   \Lambda(P) = \frac{(x_G - \beta x_G)(x_P - \beta x_P)}{(x_G - \beta x_P)(x_P - \beta x_G)} \pmod p, \qquad \Lambda(P) + \Lambda(\phi P) + \Lambda(\phi^2 P) \equiv 0 \pmod p
   $$

   Из этого тождества выведен и экспериментально подтверждён точный энтропийный анализ: теорема схлопывания фазовой сигнатуры (`sig ≡ pair(δ - 2)`) и доказательство независимости `y`-бита как последнего независимого бита поверх x-only инвариантов.
2. **Алгебраический инвариант `K3 = x^3 mod p` как fast-path вместо `min(x, βx, β²x)`:** в классических реализациях GLV-rho/kangaroo орбиту $\{\pm P, \pm\phi P, \pm\phi^2 P\}$ канонизируют на каждом шаге через `min(x, βx, β²x)`, что дорого по полевым операциям. Проверка distinguished-point и индексация таблицы напрямую по `K3 = x^3 mod p` (всего 2 полевых умножения в `fast_cube_k1`) дала **×12.9** ускорения в GLV-режиме `kangaroo_benchmark` сама по себе (до **×33** с батч-инверсией) и позволила сжать таблицу BSGS до **9–11 Б/строку** (`CBT3-trunc`, **22 M/s**).
3. **Честная карта барьера $\sqrt{W}$:** закрыты 4 класса популярных гипотез об «обходе $\sqrt{W}$» (многомерные решётки для CM $-3$, угловая геометрия и FFT-спектр $\Lambda$, гиперболические подъёмы, гибрид классика + Гровер).

| Уже известно в литературе (Prior Art) | Самостоятельный вклад этого репозитория |
|---|---|
| Симметрия $C_6 = \langle-\phi\rangle$ на $j=0$ и фактор $\sqrt{6}$ в rho/kangaroo/BSGS (Duursma–Gaudry–Morain 1999; GLV 2001; Galbraith–Wang–Zhang, ePrint 2015/605) | Формула $\Lambda(P)$, тождество $\sum_{j=0}^2 \Lambda(\phi^j P) \equiv 0 \pmod p$ и строгие теоремы энтропии (`sig ≡ pair(δ - 2)`, независимость `y`-бита) |
| Кольцо инвариантов $\mathbb{F}_p[x]^{\mu_3} = \mathbb{F}_p[x^3]$ в алгебре ($x^3 = y^2 - 7$ на `secp256k1`) | Применение `K3 = x^3 mod p` как дешёвого $C_6$-инвариантного DP-триггера и ключа таблицы (замена `min(x, βx, β²x)` → **×12.9** в GLV-кенгуру) |
| Усечённые BSGS-таблицы с отложенной проверкой (Chatzigiannis–Chalkias–Nikolaenko, ePrint 2021/899; Bernstein–Lange, ePrint 2012/458) | Адаптация под $C_6$-пространство (`CBT3-48/64` + кэш-блочный Bloom + x-only Brier–Joye walk + mirror-tiling $2R-1$: **×11.8–14.4** по `bytes × giants`) |
| Интервальные кенгуру с отрицанием и стадом (Galbraith–Pollard–Ruprai 2010/2013; van Oorschot–Wiener 1999) | Открытый воспроизводимый C++-стенд (`eng_bsgs`, `kangaroo_benchmark`, 13 регрессионных тестов) и закрытая сводка отрицательных гипотез ([STAGE7_AND_PRIOR_ART.md](docs/STAGE7_AND_PRIOR_ART.md)) |

---

## Ключевые результаты

### 1. Движок `eng_bsgs` (1M строк, 16 потоков, `--glv-orbit`)

| Этап | Конфигурация | Giant steps/s | Ускорение vs baseline | Размер таблицы (1M) |
|---|---|---:|---:|---:|
| Baseline (01.12) | RAM, аффинный giant-walk | 2.50–2.66 M/s | 1.00× | 65 MB (`CBT1`) |
| Дифф. обход (01.12) | RAM, x-only Brier–Joye walk | 6.57 M/s | 2.55× | 65 MB (`CBT1`) |
| K1 + батч атомиков (`39b8d15`) | `ModSquareK1`, `fast_cube_k1`, fused `t1`, flush раз в 512 | **10.70 M/s** | **4.15×** | 65 MB (`CBT1`) |
| + Кэш-блочный Bloom (`39b8d15`) | 2 MB blocked Bloom + zero-copy `hi64` | **17.03 M/s** | **6.60×** | 65 MB + 2 MB |
| **`CBT3-64` mmap** (`39b8d15`) | 11 Б/строку (8 Б `K3` + 3 Б pos) + ленивый Bloom | **22.00 M/s** | **~8.5×** | **10.49 MB (5.91× сжатие)** |
| **`CBT3-48` mmap** (`39b8d15`) | 9 Б/строку (6 Б `K3` + 3 Б pos) + ленивый Bloom | **21.57 M/s** | **~8.4×** | **8.58 MB (7.22× сжатие)** |

- **Мемоизация и чекпоинты:** sidecar-кеш валидации `CBT1` на 4M строк (248 MB) ускоряет повторный старт с **5.92 s → 0.05 s (~118×)**; атомарные kill/resume чекпоинты не дают измеримого оверхеда.
- **Mirror-tiling:** доказан и верифицирован потолок бесшовного шага гигантов $S = 2R - 1$ (`C = [R, 2R-1]`, `--giant-stride 2R-1`, минус 2× гигантов). В связке с `CBT3-64`/`CBT3-48` произведение `bytes × giants` падает в **11.8×–14.4×**.
- **Бит-эквивалентность и регрессии:** оптимизации дают побайтово идентичный `CBT1`-payload; все **13/13** тестовых наборов (включая [keyhunt/test_cbt3.py](keyhunt/test_cbt3.py), [keyhunt/test_giant_degenerate.py](keyhunt/test_giant_degenerate.py), [keyhunt/test_binary_table.py](keyhunt/test_binary_table.py)) — **ALL PASS**.

### 2. Движок `kangaroo_benchmark` (`seed = 20261118`, 16 потоков)

| Режим | Параметры | `steps/√W` | `steps/s` | Wall time | Ускорение (`sps` / `wall`) |
|---|---|---:|---:|---:|---:|
| Baseline (non-GLV) | `b28 H2 dp10 unif` (16t) | 3.0869 | 1.45 M/s | 0.558 s | 1.00× / 1.00× |
| + DP fast-path (`c519615`) | `b28 H2 dp10 unif` (16t) | **3.0869** | **2.70 M/s** | **0.300 s** | **1.86× / 1.86×** (бит-идентично) |
| Baseline (GLV) | `b24 H2 dp8 unif` (16t) | 3.5305 | 0.26 M/s | 0.901 s | 1.00× / 1.00× |
| + `K3`-DP fast-path (`c519615`) | `b24 H2 dp8 unif` (16t) | 3.4884 | **3.31 M/s** | **0.069 s** | **12.9× / 13.1×** |
| + 64-стадо (`c519615`, GLV) | `b24 H64 dp8 unif` (16t) | 4.1357 | **8.50 M/s** | **0.032 s** | **33.1× / 28.3×** |
| **GPR dual-wild + 64-стадо** | `b28 H64 dp6 geom` (32t) | **2.4519** | **23.33 M/s** | **0.055 s** (32t) | **16.1× / ~20× wall** |
| **GPR dual-wild (`W = 2^34`)** | `b34 H64 dp10 pow2/geom` (16t) | **2.19 / 2.07** | **19.58 M/s** | **0.235 s** | 16/16 solved (~15 ms / ключ) |

> **Важно о воспроизводимости:** замеры `kangaroo_benchmark` в GLV-режиме до коммита `ef8c845` недействительны (ранее содержали z-зависимый индекс прыжка с константой 40–74 и гонку `Secp256K1::Init()` между потоками). В текущей версии обе проблемы устранены и закрыты диагностическими проверками.

---

## Математические результаты (положительные и закрытые отрицательные)

### Подтверждённые конструкции
- **Тождество кросс-отношения $\Lambda(P)$ и схлопывание энтропии (`sig ≡ pair(δ - 2)`):** из нулевой суммы орбиты $\Lambda(P)+\Lambda(\phi P)+\Lambda(\phi^2 P) \equiv 0 \pmod p$ старшие биты разностей $(d_{01}, d_{12})$ детерминированы старшими битами пары $(\Lambda_0, \Lambda_1)$ — хранение фазовой сигнатуры не добавляет энтропии и сдвигает пуассоновскую $\delta$-стену на 2 бита вправо.
- **Независимость `y`-бита:** `ybit(δ) == pair(δ)` на всех 162 ячейках свипа — знак $y$ даёт ровно 1 последний независимый бит поверх x-only инвариантов.
- **Ускорение орбиты через `K3 = x^3 mod p`:** построение 6-орбиты через рациональные формулы $x(\phi P)=\beta x(P)$ быстрее скалярного умножения в **2.89×**, а `K3` инвариантен на всей орбите $\{\pm P, \pm\phi P, \pm\phi^2 P\}$.

### Строго закрытые отрицательные гипотезы
- **Многомерные решётки (`NO-GO`):** [docs/LATTICE_NOGO.md](docs/LATTICE_NOGO.md) — для CM-дискриминанта $-3$ ($\operatorname{End}(E) = \mathbb{Z}[\omega]$) второго независимого эндоморфизма нет; 2D LLL-минимум $0.91\sqrt{n}$ уже на границе Гаусса.
- **«Синус-аналогия» (угловая геометрия $\Lambda$):** проверены и закрыты круговая 60°-геометрия ($\phi$-эквивариантности нет), аддитивность углов ($\chi^2/\text{dof} = 1.005$ на $10^6$ тройках) и FFT-спектр вдоль скаляра (плоский белый шум, PRF-природа).
- **Гиперболические подъёмы $\Lambda$:** [docs/HYPERBOLIC_LAMBDA_CONSTRUCTIONS.md](docs/HYPERBOLIC_LAMBDA_CONSTRUCTIONS.md) — $p$-адический подъём на границу Брюа–Титтса вырожден на первом уровне редукции, комплексный CM-подъём не имеет канонического выбора без DLP.
- **Квантовый гибрид «классика + Гровер»:** на гейт-уровне (Cuccaro-аддер, $799\,277$ Тоффоли при $n=256$) кроссовер $W^* \ge 2^{37}$ (реалистично $2^{40}\text{–}2^{55}$), так что для реальных масштабов остаётся только Шор.

---

## Быстрый старт: сборка, запуск и тесты

### Сборка движков (Linux, `g++`, `make`)

```bash
cd keyhunt
make -B eng_bsgs
make -B kangaroo_benchmark
make -B test_diff_walk
```

### Примеры запуска

```bash
# 1) eng_bsgs: 1M строк, GLV + дифф. обход + кэш-блочный Bloom + дамп в CBT3-64 (10.5 MB)
./eng_bsgs \
  --target 03fd297e055e8afa5a756c1693fc5436d8eafc941b0d10fac37840c7fc0b1a3bfa \
  --start 0x4000000000000000000000000000000000 \
  --size 200000000000000 --baby-rows 1000000 --threads 16 --glv-orbit \
  --binary-format cbt3 --cbt3-bits 64 --dump-table-binary /tmp/t1m.cbt3

# 2) eng_bsgs: mmap-скан по CBT3-64 (~22M giant steps/s на 16 потоках)
./eng_bsgs \
  --target 03fd297e055e8afa5a756c1693fc5436d8eafc941b0d10fac37840c7fc0b1a3bfa \
  --start 0x4000000000000000000000000000000000 \
  --size 40000000000000 --segment 40000000000000 --threads 16 --glv-orbit \
  --table-binary /tmp/t1m.cbt3

# 3) kangaroo_benchmark: GPR dual-wild + 64-стадо + pow2 на окне W = 2^34
./kangaroo_benchmark \
  --bits 34 --trials 16 --threads 16 --dp-bits 10 \
  --herd 64 --jump-mode pow2 --negation-map
```

### Прогон всех 13 регрессионных тестов `eng_bsgs`

```bash
cd keyhunt
./test_diff_walk
PYTHONPATH=../experiments bash -c 'for t in \
  test_cbt3.py test_giant_degenerate.py test_giant_stride.py \
  test_partner_table.py test_eng_bsgs.py test_canonical_k3.py \
  test_lambda_priority.py test_lambda_cover.py test_cover_checkpoint.py \
  test_cbt1_cache.py test_binary_table.py test_representatives_file.py; do
    echo "=== $t ==="; python3 "$t" || exit 1
done'
```

---

## Структура репозитория и происхождение кода

```text
ECDSA-research/
├── README.md                          краткая сводка и быстрый старт (этот файл)
├── PROGRESS_MEMO.md                   полный хронологический журнал всех экспериментов
├── docs/
│   ├── STAGE7_AND_PRIOR_ART.md        итоговые таблицы ЭТАПа 7 и обзор IACR ePrint
│   ├── LATTICE_NOGO.md                формальный NO-GO по многомерным решёткам (CM -3)
│   ├── HYPERBOLIC_LAMBDA_CONSTRUCTIONS.md  анализ p-адического и CM-подъёмов Lambda
│   ├── RESEARCH_DETAILS.md            архив полной подробной монографии по ранним фазам
│   ├── PUBLIC_KEY_RECOVERY_GUIDE.md   руководство по восстановлению ключей
│   ├── W1_SECTOR_COVERAGE_RESULTS.md  результаты секторного покрытия
│   └── QA_2026-10-29_ERRORS_AND_FIXES.md   разбор найденных ошибок и фиксов
├── experiments/                       Python-скрипты всех экспериментов (GLV, углы, δ-свип, QIP, гиперболика)
├── results/                           артефакты прогонов (JSON, CSV)
├── figures/                           графики (PNG, SVG)
├── tables/                            файлы представителей орбит и канонические выборки
└── keyhunt/                           форк upstream keyhunt + авторские движки и тесты
    ├── eng_bsgs.cpp, ENG_BSGS.md      авторский сегментированный GLV-BSGS (CBT1/CBT2/CBT3, Bloom, x-only walk)
    ├── kangaroo_benchmark.cpp         авторский стенд bounded Pollard/GPR Kangaroo (herd batching, K3-DP)
    └── test_*.py, test_diff_walk.cpp  13 регрессионных и чёрноящичных тестовых наборов
```

**Происхождение кода:** всё вне `keyhunt/` — авторский код и данные исследования. Внутри `keyhunt/` ядро `secp256k1/` и базовые файлы взяты из апстрима [albertobsd/keyhunt](https://github.com/albertobsd/keyhunt) (MIT, коммит `2134a20`, апстрим-движок `keyhunt.cpp` не модифицировался); авторские добавления — `eng_bsgs.cpp`, `ENG_BSGS.md`, `kangaroo_benchmark.cpp`, `test_diff_walk.cpp`, `bench_glv_row.cpp`, все `test_*.py` и конвейер `CBT1`/`CBT2`/`CBT3`.
