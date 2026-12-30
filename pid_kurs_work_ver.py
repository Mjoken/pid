# -*- coding: utf-8 -*-
"""
КУРСОВАЯ РАБОТА: частотно-аналитический синтез ПИД-регулятора.

Реализованы пункты 1-24 алгоритма задания:
  1-2   полиномы B(s), A(s) и передаточная функция W(s) = B(s)/A(s);
  3-4   ВЧХ, МЧХ, АЧХ, ФЧХ, ЛАЧХ, ЛФЧХ и их графики;
  5-6   реакция объекта на импульс w(t) и на ступеньку h(t);
  7-8   время установления по полосе 5 % и перерегулирование объекта;
  9-10  K = W(0) и Ki = 1/(c1*K) — однозначно, без перебора;
  11-12 зависимости Kp(w_z), Kd(w_z) и их графики;
  13-14 оценки времени 3/gamma, 3/eta и перерегулирования exp(-pi/mu)*100 %;
  15-22 оптимум по min t_max: коэффициенты, R(s), Wz(s), h(t), t_y, sigma;
  23-24 оптимум по min sigma_оц.

Устойчивость проверяется критерием Гурвица (с классификацией границ) и по корням.
Знаки коэффициентов регулятора не ограничиваются: у неустойчивых объектов с K < 0
отрицательные Ki/Kd — корректное и единственно возможное решение.

Зависимости:  pip install numpy scipy matplotlib psutil
Запуск GUI:   python pid_kurs.py
Пакетно:      python pid_kurs.py --cli --all-examples --repeat 3 --out-dir pid_output
"""

import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import time
import tracemalloc
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from scipy import signal
from scipy.optimize import brentq

import matplotlib

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    HAS_MPL_GUI = True
except Exception:
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    HAS_MPL_GUI = False

from matplotlib.ticker import LogFormatterSciNotation, LogLocator, MaxNLocator, NullFormatter

try:
    import psutil

    HAS_PSUTIL = True
except Exception:
    psutil = None
    HAS_PSUTIL = False


APP_TITLE = "Курсовая работа — Синтез ПИД-регулятора"
MIB = 1024.0 * 1024.0
SIM_T_MAX = 20000.0          # предельный горизонт моделирования, с
SIM_T_POINTS = 1500          # точек на каждый масштаб времени

DARK_THEME = {
    "bg": "#12161f", "panel": "#181e2a", "card": "#1f2737", "hover": "#263146",
    "fg": "#e6edf7", "muted": "#9fb0c7", "accent": "#4da3ff", "border": "#2d394f",
    "input_bg": "#0e121a", "plot_bg": "#141a24", "grid": "#2a3548",
    "c1": "#4da3ff", "c2": "#34d399", "c3": "#fbbf24", "c4": "#f87171",
}
LIGHT_THEME = {
    "bg": "#f3f5f8", "panel": "#ffffff", "card": "#ffffff", "hover": "#e5e7eb",
    "fg": "#111827", "muted": "#4b5563", "accent": "#1d4ed8", "border": "#cbd5e1",
    "input_bg": "#ffffff", "plot_bg": "#ffffff", "grid": "#cccccc",
    "c1": "#1d4ed8", "c2": "#047857", "c3": "#b45309", "c4": "#b91c1c",
}
ACTIVE_PALETTE = dict(DARK_THEME)   # обновляется при переключении темы

# Примеры для экспериментальной части: устойчивые и неустойчивые, порядки 1/2/3.
OBJECTS = [
    ("Устойчивый, 1-й порядок", [2.5], [0.8, 1.0]),
    ("Устойчивый, 2-й порядок", [4.0], [1.0, 1.2, 4.0]),
    ("Устойчивый, 3-й порядок", [1.0], [1.0, 3.0, 3.0, 1.0]),
    ("Неустойчивый, 1-й порядок", [1.5], [1.0, -2.5]),
    ("Неустойчивый, 2-й порядок", [2.0], [1.0, -2.0, 3.0]),
    ("Неустойчивый, 3-й порядок", [1.0, 2.0], [1.0, -1.0, 1.0, 3.0]),
]
EXAMPLES = {name: (num, den) for name, num, den in OBJECTS}

# Вкладки с графиками: ключ фигуры -> понятное название вкладки
GRAPH_TABS = [
    ("freq", "Частотные характеристики"),
    ("time", "Реакция объекта во времени"),
    ("synth", "Коэффициенты и оценки"),
    ("closed", "Переходный процесс с ПИД"),
]

# Расшифровка переменных для всплывающих подсказок.
FIELD_HINTS = {
    "example": "Готовые объекты для экспериментальной части.\n"
               "Устойчивые и неустойчивые, порядки 1, 2 и 3.\n"
               "Выбор подставляет коэффициенты B(s) и A(s).",
    "num": "B(s) — числитель передаточной функции объекта W(s) = B(s)/A(s).\n"
           "Коэффициенты от старшей степени s к младшей, через пробел.\n"
           "«2.5» → 2.5;   «1 2» → s + 2.\n"
           "B(0) участвует в статическом усилении K = W(0) = B(0)/A(0).",
    "den": "A(s) — знаменатель W(s); его степень = порядок объекта.\n"
           "Корни A(s) = 0 — полюса объекта: все Re < 0 → устойчив,\n"
           "есть Re > 0 → неустойчив.\n"
           "«0.8 1» → 0.8s + 1 (полюс −1.25);\n"
           "«1 -2.5» → s − 2.5 (полюс +2.5, неустойчивый).",
    "pm": "φ_z — желаемый запас устойчивости по фазе, градусы (обычно 30…60).\n"
          "Задаёт фазу разомкнутого контура на частоте запаса:\n"
          "arg L(jω_z) = −180° + φ_z.\n"
          "Больше φ_z → меньше колебаний, но медленнее реакция.",
    "lam": "λ — желаемый запас устойчивости по амплитуде, раз; λ > 0.\n"
           "На частоте запаса |L(jω_z)| = 1/λ.  λ = 2 ≈ 6 дБ.\n"
           "Больше λ → более «осторожный» регулятор и медленный контур.",
    "c1": "c1 — требуемый коэффициент скоростной ошибки, c1 ≠ 0.\n"
          "Kv = lim_{s→0} s·R(s)W(s) = Ki·K = 1/c1.\n"
          "Отсюда однозначно (п.9–10): Ki = 1/(c1·K) = A(0)/(c1·B(0)).\n"
          "У неустойчивых объектов Ki может быть отрицательным — это нормально.",
    "wmin": "ω_min — нижняя граница сетки частот запаса ω_z, рад/с; должна быть > 0.",
    "wmax": "ω_max — верхняя граница сетки частот запаса ω_z, рад/с; ω_max > ω_min.\n"
            "Слишком широкий диапазон «размазывает» оптимум: сузьте его\n"
            "вокруг найденного минимума для уточнения.",
    "wcnt": "N — число точек логарифмической сетки ω_z, N ≥ 2.\n"
            "Больше точек → точнее оптимум и дольше расчёт.",
    "omega": "ω_z (частота запаса) — частота, на которой задаются условия\n"
             "|L(jω_z)| = 1/λ и arg L(jω_z) = −180° + φ_z.\n"
             "По ней однозначно вычисляются Kп и Kд (п.11 задания).",
    "dark": "Переключение тёмной/светлой палитры интерфейса и графиков.",
    "open": "После сохранения автоматически открыть папку с результатами.",
    "show_open": "Показывать на графике переходного процесса реакцию объекта\n"
                 "БЕЗ регулятора. Полезно для сравнения, но перегружает график,\n"
                 "поэтому по умолчанию выключено.",
    "run": "Полный расчёт: характеристики объекта, синтез по сетке ω_z,\n"
           "проверка по Гурвицу, два оптимума и переходные процессы.",
    "save": "Сохранить пакет: TXT-отчёт, 4 PNG-графика, таблицы CSV и JSON.",
    "opendir": "Открыть папку, в которую последний раз сохранялся пакет результатов.",
}

INSTRUCTION_TEXT = """ИНСТРУКЦИЯ (КУРСОВАЯ РАБОТА — ЧАСТОТНО-АНАЛИТИЧЕСКИЙ СИНТЕЗ ПИД-РЕГУЛЯТОРА)

ГЛАВА 1. КРАТКАЯ ТЕОРИЯ

1.1. Объект и регулятор
Объект: W(s) = B(s)/A(s), коэффициенты вводятся от старшей степени s к младшей.
Порядок объекта — степень A(s). Корни A(s) = 0 — полюса объекта.
ПИД-регулятор: R(s) = Kp + Ki/s + Kd*s = (Kd*s^2 + Kp*s + Ki)/s.
Замкнутая система: Wz(s) = B(s)*N_R(s) / (A(s)*s + B(s)*N_R(s)), N_R — числитель R(s).

1.2. Устойчивость
Объект устойчив, если все полюса имеют Re < 0. Для замкнутой системы строится
характеристический полином D(s) = A(s)*s + B(s)*N_R(s) и матрица Гурвица.
Все главные миноры > 0 — устойчив; Δ_n = 0 — апериодическая граница;
Δ_(n-1) = 0 — колебательная граница; иначе неустойчив. Знак полинома нормируется
по старшему коэффициенту: умножение на −1 корней не меняет.

1.3. Что показывают характеристики
ВЧХ и МЧХ — вещественная и мнимая части W(jω).
АЧХ — модуль |W(jω)|, ФЧХ — фаза в градусах.
ЛАЧХ — тот же модуль в децибелах: 20lg|W|. ЛФЧХ — lg|φ(ω)| по формуле задания.
Реакция на импульс w(t) и на ступеньку h(t) — поведение объекта во времени.
Время установления t_y — момент последнего выхода за полосу ±5 % от h(∞).
Перерегулирование sigma — насколько пик превышает установившееся значение, в %.

1.4. Синтез
K = W(0); Ki = 1/(c1*K) — однозначно по п.9–10, перебора Ki нет.
    θ(ω_z) = −180° + φ_z − φ(ω_z)
    Kp(ω_z) = cos θ / (λ*A(ω_z))
    Kd(ω_z) = ( sin θ / (λ*A(ω_z)) + Ki/ω_z ) / ω_z
По корням D(s): eta = −max Re (степень устойчивости), gamma = −min Re (быстродействие),
mu = max(|Im|/|Re|) — колебательность.
Оценки: нижняя 3/gamma, верхняя 3/eta, перерегулирование exp(−pi/mu)*100 %.
Критерий 1 — минимум верхней оценки времени; критерий 2 — минимум оценки
перерегулирования (при равенстве оценок берётся вариант с меньшим временем).

ГЛАВА 2. ГРАФИКИ — ЧТО НА КАКОЙ ВКЛАДКЕ

Вкладка «Частотные характеристики» — 6 графиков объекта:
вещественная и мнимая части, модуль, фаза, модуль в дБ, логарифм фазы.

Вкладка «Реакция объекта во времени» — 2 графика:
реакция объекта на импульс и на единичную ступеньку (без регулятора).

Вкладка «Коэффициенты и оценки» — 4 графика по частоте запаса ω_z:
Kп(ω_z), Kд(ω_z), оценки времени (нижняя и верхняя), оценка перерегулирования.
Тонкая линия — все частоты, точки — устойчивые (допустимые) варианты,
крупные маркеры — выбранные оптимумы.

Вкладка «Переходный процесс с ПИД» — 2 графика (по одному на критерий):
уставка r(t) = 1, полоса ±5 % и выход системы с регулятором.
Пунктирная кривая «объект без регулятора» добавляется галочкой слева.

На всех графиках работает панель matplotlib: масштаб, перемещение, сохранение в PNG.
Цвета графиков переключаются вместе с темой оформления.

ГЛАВА 3. РАБОТА С ПРОГРАММОЙ

3.1. Запуск
Зависимости:      pip install numpy scipy matplotlib psutil
Оконный режим:    python pid_kurs.py
Все 6 объектов:   python pid_kurs.py --cli --all-examples --repeat 3 --out-dir pid_output
Свой объект:      python pid_kurs.py --cli --num "4" --den "1 1.2 4" --out-dir ./out
С объектом без регулятора на графике: добавьте флаг --show-open

3.2. Ввод
Выберите готовый объект или впишите B(s) и A(s) через пробел (запятая как разделитель
десятичной части допускается). Задайте φ_z, λ, c1 и сетку частот.
Наведите курсор на подпись или поле — появится подсказка с расшифровкой переменной.

3.3. Расчёт
Кнопка «Выполнить синтез». Отбрасываются только неустойчивые варианты (по Гурвицу
и по корням); знаки коэффициентов не ограничиваются.
Вкладка «Результаты»: K и Kv, миноры Гурвица для A(s) и для замкнутого полинома,
коэффициенты, R(s), Wz(s), оценки, фактические запасы, t_y, sigma и ресурсы ЭВМ.

3.4. Сохранение
«Сохранить пакет (TXT + PNG)»: отчёт .txt, 4 PNG (_freq, _time, _synth, _closed),
таблицы _summary.csv и _summary.json. В пакетном режиме дополнительно создаются
all_objects_summary.csv/.json и environment.txt.

ГЛАВА 4. ОСОБЕННОСТИ МЕТОДА И РЕСУРСЫ

4.1. Свободный член замкнутого полинома D(0) = B(0)*Ki = A(0)/c1. Все коэффициенты D
должны быть одного знака. Если старший коэффициент D не зависит от регулятора
(объект 2-го и выше порядка с числителем низкой степени), требуется A(0)/c1 > 0.
Для объекта 1-го порядка старший коэффициент равен a1 + B(0)*Kд и управляется Kд,
поэтому неустойчивый объект 1-го порядка синтезируется, но с отрицательными Ki и Kд.
Для квадратного замкнутого полинома (объект 1-го порядка) минимумы 3/eta и exp(−pi/mu)
достигаются в одной точке — на апериодической границе, поэтому оба критерия совпадают.
Частота запаса ω_z не является частотой среза: на ней |L| = 1/λ, а не 1, поэтому
фактические запасы устойчивости считаются отдельно и приводятся в отчёте.

4.2. Ресурсы. Время — по этапам алгоритма (характеристики объекта, синтез, моделирование,
выгрузка). Память ЭВМ — RSS процесса (psutil или средства ОС): до расчёта, после,
прирост и пик; пик включает базовый расход GUI и библиотек. Дополнительно приводится
память аллокаций Python (tracemalloc) и среда исполнения (ОС, CPU, версии библиотек).
"""


@dataclass(frozen=True)
class SummaryRow:
    """Строка сводной таблицы результатов (CSV/JSON)."""

    object_name: str
    criterion: str
    omega_z: float
    kp: float
    ki: float
    kd: float
    static_gain_k: float
    kv_fact: float
    t_min_est: float
    t_max_est: float
    sigma_est_pct: float
    settling_sim_s: float
    overshoot_sim_pct: float
    final_value: float
    horizon_s: float
    settling_reached: bool
    phase_crossings: str
    gain_crossings: str
    elapsed_s: float
    stages_s: str
    cur_mem_kib: float
    peak_mem_kib: float
    rss_start_mib: float
    rss_end_mib: float
    rss_delta_mib: float
    rss_peak_mib: float
    environment: str


# ---------------------------------------------------------------------------
# Всплывающие подсказки
# ---------------------------------------------------------------------------
class Tooltip:
    """Подсказка при наведении курсора: расшифровка переменной/параметра."""

    def __init__(self, widget, text: str, delay_ms: int = 420, wrap: int = 380):
        self.widget, self.text, self.delay, self.wrap = widget, text, delay_ms, wrap
        self._id = None
        self._win = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<FocusOut>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        if self.text:
            self._id = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._id is not None:
            try:
                self.widget.after_cancel(self._id)
            except Exception:
                pass
            self._id = None

    def _show(self):
        if self._win is not None:
            return
        p = ACTIVE_PALETTE
        try:
            x = self.widget.winfo_rootx() + 16
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except Exception:
            return
        self._win = tk.Toplevel(self.widget)
        self._win.wm_overrideredirect(True)
        self._win.wm_geometry(f"+{x}+{y}")
        try:
            self._win.attributes("-topmost", True)
        except Exception:
            pass
        box = tk.Frame(self._win, bg=p["border"])
        box.pack()
        tk.Label(box, text=self.text, justify=tk.LEFT, anchor="w", bg=p["card"], fg=p["fg"],
                 padx=10, pady=7, wraplength=self.wrap, font=("Segoe UI", 9)).pack(padx=1, pady=1)

    def _hide(self, _event=None):
        self._cancel()
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None


# ---------------------------------------------------------------------------
# Учёт вычислительных ресурсов
# ---------------------------------------------------------------------------
def process_rss_bytes() -> int:
    """Текущий RSS процесса (физическая память ЭВМ), байт."""
    if HAS_PSUTIL:
        try:
            return int(psutil.Process().memory_info().rss)
        except Exception:
            pass
    system = platform.system()
    if system == "Linux":
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            pass
    if system == "Windows":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = k32.GetCurrentProcess()
            for lib_name, fname in (("psapi", "GetProcessMemoryInfo"),
                                    ("kernel32", "K32GetProcessMemoryInfo")):
                try:
                    lib = ctypes.windll.LoadLibrary(lib_name)
                    fn = getattr(lib, fname)
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                    fn.restype = ctypes.c_int
                    if fn(handle, ctypes.byref(pmc), pmc.cb):
                        return int(pmc.WorkingSetSize)
                except Exception:
                    continue
        except Exception:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if system == "Darwin" else ru * 1024)
    except Exception:
        return 0


def process_peak_rss_bytes() -> int:
    """Пиковый RSS за время жизни процесса (включая базовый расход GUI/библиотек)."""
    system = platform.system()
    if HAS_PSUTIL and system == "Windows":
        try:
            return int(psutil.Process().memory_info().peak_wset)
        except Exception:
            pass
    if system == "Linux":
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except Exception:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if system == "Darwin" else ru * 1024)
    except Exception:
        return process_rss_bytes()


def memory_source() -> str:
    if HAS_PSUTIL:
        return f"psutil {psutil.__version__}"
    return "средства ОС (psutil не установлен)"


def environment_info() -> str:
    """Сведения о среде исполнения — для воспроизводимости результатов."""
    try:
        import scipy

        sp_v = scipy.__version__
    except Exception:
        sp_v = "?"
    return (f"Python {platform.python_version()}, {platform.system()} {platform.release()} "
            f"({platform.machine()}), CPU: {os.cpu_count()}, numpy {np.__version__}, "
            f"scipy {sp_v}, matplotlib {matplotlib.__version__}; память: {memory_source()}")


class StageTimer:
    """Хронометраж по этапам алгоритма: with timer.stage('имя'): ..."""

    def __init__(self):
        self.stages = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - start)

    @property
    def total(self) -> float:
        return time.perf_counter() - self._t0


class NoTimer:
    """Заглушка: позволяет вызывать with tm.stage(...) без хронометража."""

    def stage(self, name: str):
        return nullcontext()


# ---------------------------------------------------------------------------
# Полиномы и проверки
# ---------------------------------------------------------------------------
def parse_coeffs(text: str) -> np.ndarray:
    """Разбирает строку коэффициентов (пробелы, ';', десятичная запятая)."""
    parts = [p.strip().replace(",", ".") for p in str(text).replace(";", " ").split()]
    vals = [float(p) for p in parts if p]
    if not vals:
        raise ValueError("Список коэффициентов пуст.")
    return np.array(vals, dtype=float)


def clean_poly(coeffs) -> np.ndarray:
    """Удаляет ведущие нули, сохраняя хотя бы один элемент."""
    arr = np.asarray(coeffs, dtype=float)
    trimmed = np.trim_zeros(arr, "f")
    return trimmed if len(trimmed) > 0 else np.array([0.0], dtype=float)


def poly_to_str(coeffs, var: str = "s") -> str:
    """Полином в читаемом виде по убыванию степеней."""
    arr = clean_poly(coeffs)
    if len(arr) == 1 and abs(arr[0]) < 1e-12:
        return "0"
    deg = len(arr) - 1
    terms = []
    for i, c in enumerate(arr):
        if abs(c) < 1e-12 and len(arr) > 1:
            continue
        power = deg - i
        val = abs(c)
        if power == 0:
            part = f"{val:.4g}"
        elif power == 1:
            part = var if abs(val - 1.0) < 1e-9 else f"{val:.4g}*{var}"
        else:
            part = f"{var}^{power}" if abs(val - 1.0) < 1e-9 else f"{val:.4g}*{var}^{power}"
        if not terms:
            terms.append(f"-{part}" if c < 0 else part)
        else:
            terms.append((" - " if c < 0 else " + ") + part)
    return "".join(terms) if terms else "0"


def static_gain(num, den) -> float:
    """п.9: коэффициент статического усиления объекта K = W(0)."""
    d0 = float(np.polyval(clean_poly(den), 0.0))
    n0 = float(np.polyval(clean_poly(num), 0.0))
    if abs(d0) < 1e-12:
        raise ValueError("A(0) = 0: объект содержит интегратор, W(0) не определено.")
    return n0 / d0


def integral_gain(num, den, c1: float):
    """п.10: Ki = 1/(c1*K). Возвращает (Ki, K)."""
    if abs(c1) < 1e-12:
        raise ValueError("Коэффициент скоростной ошибки c1 не должен быть нулевым.")
    k0 = static_gain(num, den)
    if abs(k0) < 1e-12:
        raise ValueError("W(0) = 0: коэффициент Ki по п.10 задания не определён.")
    return 1.0 / (k0 * c1), k0


def format_minors(minors) -> str:
    """Главные миноры Гурвица строкой для отчёта."""
    if not minors:
        return "нет (критерий неприменим)"
    return ", ".join(f"Δ{i + 1}={v:.6g}" for i, v in enumerate(minors))


def validate_inputs(w_min, w_max, w_count, pm, lam, c1):
    """Проверка корректности показателей качества и сетки частот."""
    if not (np.isfinite(w_min) and w_min > 0):
        raise ValueError("ω_min должен быть конечным и > 0.")
    if not (np.isfinite(w_max) and w_max > w_min):
        raise ValueError("ω_max должен быть конечным и больше ω_min.")
    if int(w_count) < 2:
        raise ValueError("Число точек ω должно быть не меньше 2.")
    if not (np.isfinite(pm) and 0.0 < pm < 180.0):
        raise ValueError("Запас по фазе φ_z должен быть в диапазоне (0; 180) градусов.")
    if not (np.isfinite(lam) and lam > 0):
        raise ValueError("Запас по амплитуде λ должен быть > 0.")
    if not np.isfinite(c1) or abs(c1) < 1e-12:
        raise ValueError("Коэффициент скоростной ошибки c1 не должен быть нулевым.")


# ---------------------------------------------------------------------------
# Моделирование во времени
# ---------------------------------------------------------------------------
def _uniform_blocks(t, rtol: float = 1e-3):
    """Разбивает сетку времени на блоки с одинаковым шагом.

    scipy.signal.step/impulse/lsim требуют РАВНОМЕРНОЙ сетки, поэтому двухмасштабная
    сетка разбивается на равномерные участки. Каждый участок пересоздаётся через
    linspace — это гарантирует равномерность с машинной точностью.
    Соседние блоки имеют общий узел, что позволяет переносить состояние системы.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    if n < 2:
        raise ValueError("Сетка времени должна содержать не менее двух точек.")
    if n == 2:
        return [t]
    d = np.diff(t)
    bounds = [0]
    ref = d[0]
    for i in range(1, n - 1):
        if not np.isclose(d[i], ref, rtol=rtol, atol=0.0):
            bounds.append(i)
            ref = d[i]
    bounds.append(n - 1)
    blocks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            blocks.append(np.linspace(float(t[a]), float(t[b]), b - a + 1))
    return blocks


def safe_tf_response(func, num, den, t):
    """Отклик передаточной функции на единичное воздействие.

    Равномерная сетка — scipy.signal.step/impulse.
    Неравномерная (двухмасштабная) — расчёт по равномерным блокам через scipy.signal.lsim
    с переносом состояния X0 на стыках блоков. Импульсная характеристика на неравномерной
    сетке считается как свободное движение из состояния x0 = B (строго правильная ПФ).
    """
    num_c, den_c = clean_poly(num), clean_poly(den)
    if len(den_c) == 0 or (len(den_c) == 1 and abs(den_c[0]) < 1e-15):
        raise ValueError("Знаменатель передаточной функции вырожден (равен 0).")
    blocks = _uniform_blocks(t)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=signal.BadCoefficients)
        sys_tf = signal.TransferFunction(num_c, den_c)
        with np.errstate(over="ignore", invalid="ignore"):
            if len(blocks) == 1:
                _, y = func(sys_tf, T=blocks[0])
            else:
                try:
                    ss = sys_tf.to_ss()
                except Exception:
                    ss = signal.ss(sys_tf)
                is_step = func is signal.step
                u_val = 1.0 if is_step else 0.0
                x0 = None if is_step else np.asarray(ss.B, dtype=float).ravel()
                parts = []
                for k, blk in enumerate(blocks):
                    _, yk, xk = signal.lsim(ss, U=np.full_like(blk, u_val), T=blk, X0=x0)
                    if xk is not None and len(xk) > 0:
                        x0 = np.asarray(xk[-1], dtype=float)
                    parts.append(yk if k == 0 else yk[1:])
                y = np.concatenate(parts)
    return np.real_if_close(y).astype(float)


def plant_step_response(num, den, t):
    """Реакция объекта БЕЗ регулятора на единичную ступеньку (для сравнения)."""
    try:
        y = safe_tf_response(signal.step, num, den, t)
    except Exception:
        return np.full_like(np.asarray(t, dtype=float), np.nan)
    return np.nan_to_num(y, nan=np.nan, posinf=1e9, neginf=-1e9)


def make_time_grid(poles, t_end: float) -> np.ndarray:
    """Двухмасштабная сетка: густая на быстрых колебаниях + равномерная далее."""
    poles = np.asarray(poles, dtype=complex)
    gamma = float(np.max(-np.real(poles))) if len(poles) else 1.0
    gamma = max(gamma, 1e-9)
    w_osc = float(np.max(np.abs(np.imag(poles)))) if len(poles) else 0.0
    dt = 1.0 / (25.0 * gamma)
    if w_osc > 1e-9:
        dt = min(dt, (2.0 * np.pi / w_osc) / 60.0)
    t_fast_end = min(t_end, max(30.0 * dt, 12.0 / gamma))
    if t_fast_end < t_end:
        t_fast = np.linspace(0.0, t_fast_end, SIM_T_POINTS, endpoint=False)
        t_slow = np.linspace(t_fast_end, t_end, SIM_T_POINTS)
        return np.concatenate([t_fast, t_slow])
    return np.linspace(0.0, t_end, 2 * SIM_T_POINTS)


def compute_step_metrics(t, y, y_inf=None, band: float = 0.05):
    """п.7-8, 21-22: h(∞), время установления по полосе 5 % и перерегулирование."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        return None, None, None, False
    y0 = float(y[0])
    if y_inf is None:
        y_inf = float(y[-1])
    y_inf = float(y_inf)
    amp = abs(y_inf - y0)
    if amp < 1e-9:
        return y_inf, 0.0, 0.0, False
    dev = np.abs(y - y_inf) - band * amp
    outside = np.where(dev > 0.0)[0]
    truncated = False
    if len(outside) == 0:
        ts = 0.0
    else:
        k = int(outside[-1])
        if k + 1 >= len(t):
            ts = float(t[-1])
            truncated = True
        else:
            d1, d2 = float(dev[k]), float(dev[k + 1])
            frac = d1 / (d1 - d2) if (d1 - d2) > 0 else 1.0
            ts = float(t[k] + frac * (t[k + 1] - t[k]))
    if y_inf >= y0:
        os_pct = max(0.0, (float(np.max(y)) - y_inf) / amp * 100.0)
    else:
        os_pct = max(0.0, (y_inf - float(np.min(y))) / amp * 100.0)
    return y_inf, ts, os_pct, truncated


def final_value_of(num, den):
    """Установившееся значение аналитически: отношение свободных членов полиномов."""
    d0 = float(np.polyval(clean_poly(den), 0.0))
    n0 = float(np.polyval(clean_poly(num), 0.0))
    if abs(d0) < 1e-14:
        return None
    return n0 / d0


# ---------------------------------------------------------------------------
# Устойчивость и характеристики объекта
# ---------------------------------------------------------------------------
def hurwitz_check(coeff, eps: float = 1e-9):
    """Критерий Гурвица: (устойчив, главные миноры, словесный вердикт)."""
    a = clean_poly(coeff)
    if len(a) < 2:
        return False, [], "степень полинома < 1 — критерий неприменим"
    if a[0] < 0:
        a = -a
    n = len(a) - 1
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            idx = 2 * j - i + 1
            if 0 <= idx < len(a):
                H[i, j] = a[idx]
    minors = [float(np.linalg.det(H[: k + 1, : k + 1])) for k in range(n)]
    if not all(np.isfinite(minors)):
        return False, minors, "миноры не вычислимы (численное переполнение)"
    tol = eps * max(1.0, max(abs(m) for m in minors))
    positive = [m > tol for m in minors]
    if all(positive):
        return True, minors, "устойчив: все главные миноры > 0"
    if abs(minors[-1]) <= tol and all(positive[:-1]):
        return False, minors, "апериодическая граница устойчивости (Δ_n = 0)"
    if n >= 2 and abs(minors[-2]) <= tol and all(positive[:-2]):
        return False, minors, "колебательная граница устойчивости (Δ_(n-1) = 0)"
    if np.any(a <= 0):
        return False, minors, "неустойчив: коэффициенты разных знаков"
    return False, minors, "неустойчив: есть неположительные главные миноры"


def closed_loop(num, den, kp: float, ki: float, kd: float):
    """п.18: Wz = B*N_R / (A*s + B*N_R). Возвращает числитель и знаменатель."""
    n_open = np.polymul(clean_poly(num), [kd, kp, ki])
    d_open = np.polymul(clean_poly(den), [1.0, 0.0])
    size = max(len(n_open), len(d_open))
    n_pad = np.pad(n_open, (size - len(n_open), 0))
    d_pad = np.pad(d_open, (size - len(d_open), 0))
    return clean_poly(n_pad), clean_poly(d_pad + n_pad)


def analyze_plant(num, den, w):
    """п.1-8: частотные и временные характеристики исходного объекта."""
    num_c, den_c = clean_poly(num), clean_poly(den)
    jw = 1j * w
    W = np.polyval(num_c, jw) / np.polyval(den_c, jw)
    phi_deg = np.rad2deg(np.unwrap(np.angle(W)))
    roots = np.roots(den_c) if len(den_c) > 1 else np.array([], dtype=complex)
    stable = bool(len(roots) > 0 and np.all(np.real(roots) < -1e-7))
    h_ok, h_minors, h_verdict = hurwitz_check(den_c)

    if stable:
        eta_obj = -float(np.max(np.real(roots)))
        duration = min(400.0, max(8.0, 15.0 / max(eta_obj, 1e-6)))
    else:
        rate = float(np.max(np.real(roots))) if len(roots) else 1.0
        duration = max(2.0, min(10.0, 6.0 / max(rate, 1e-3)))
    t = np.linspace(0.0, duration, 2000)
    try:
        h_t = safe_tf_response(signal.step, num_c, den_c, t)
        w_t = safe_tf_response(signal.impulse, num_c, den_c, t)
        finite_ok = bool(np.all(np.isfinite(h_t)) and np.max(np.abs(h_t)) < 1e6)
    except Exception:
        h_t = np.full_like(t, np.nan)
        w_t = np.full_like(t, np.nan)
        finite_ok = False

    k0 = final_value_of(num_c, den_c)
    if stable and finite_ok:
        y_inf, ts, os_pct, truncated = compute_step_metrics(t, h_t, y_inf=k0)
    else:
        y_inf, ts, os_pct, truncated = k0, None, None, False

    return {
        "W": W, "P": np.real(W), "Q": np.imag(W), "A": np.abs(W),
        "phi_deg": phi_deg,
        "L_db": 20.0 * np.log10(np.maximum(np.abs(W), 1e-14)),
        "Phi_log": np.log10(np.maximum(np.abs(phi_deg), 1e-12)),
        "stable": stable, "h_ok": h_ok, "h_minors": h_minors, "h_verdict": h_verdict,
        "poles": roots, "t": t, "h_t": h_t, "w_t": w_t, "finite_ok": finite_ok,
        "k0": k0, "final": y_inf, "settling": ts, "overshoot": os_pct, "truncated": truncated,
    }


def spectral_metrics(den):
    """п.13-14: eta, gamma, 3/gamma, 3/eta, mu и оценка перерегулирования."""
    den_c = clean_poly(den)
    if len(den_c) < 2:
        return None
    poles = np.roots(den_c)
    if len(poles) == 0 or not np.all(np.real(poles) < -1e-7):
        return None
    eta = -float(np.max(np.real(poles)))
    gamma = -float(np.min(np.real(poles)))
    if eta <= 0 or gamma <= 0:
        return None
    mu = max((abs(float(p.imag)) / max(1e-12, -float(p.real))
              for p in poles if abs(float(p.imag)) > 1e-9), default=0.0)
    sigma_est = 0.0 if mu < 1e-12 else float(np.exp(-np.pi / mu) * 100.0)
    return {"poles": poles, "eta": eta, "gamma": gamma, "t_lower": 3.0 / gamma,
            "t_upper": 3.0 / eta, "mu": mu, "sigma_est": sigma_est}


def _wrap180(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def estimate_margins(num, den, kp: float, ki: float, kd: float, w):
    """Фактические запасы по фазе и амплитуде; пересечения уточняются методом Брента."""
    num_c, den_c = clean_poly(num), clean_poly(den)

    def L_at(x):
        s = 1j * float(x)
        return (kp + ki / s + kd * s) * (np.polyval(num_c, s) / np.polyval(den_c, s))

    jw = 1j * w
    L = (kp + ki / jw + kd * jw) * (np.polyval(num_c, jw) / np.polyval(den_c, jw))
    mag = np.abs(L)
    ph = np.rad2deg(np.unwrap(np.angle(L)))

    def ang(x):
        return float(np.rad2deg(np.angle(L_at(x))))

    def cont_phase(x, i):
        return ph[i] + _wrap180(ang(x) - ang(w[i]))

    pm_list, wgc = [], []
    for i in np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]:
        i = int(i)
        try:
            x = float(brentq(lambda x: abs(L_at(x)) - 1.0, w[i], w[i + 1],
                             xtol=1e-12, rtol=1e-12))
        except Exception:
            x = float(w[i])
        pm_list.append(float(180.0 + cont_phase(x, i)))
        wgc.append(x)

    gm_list, wpc = [], []
    for i in np.where(np.diff(np.sign(ph + 180.0)) != 0)[0]:
        i = int(i)
        try:
            x = float(brentq(lambda x, i=i: cont_phase(x, i) + 180.0, w[i], w[i + 1],
                             xtol=1e-12, rtol=1e-12))
        except Exception:
            x = float(w[i])
        gm_list.append(float(1.0 / max(abs(L_at(x)), 1e-12)))
        wpc.append(x)

    return {"pm_actual": pm_list[0] if pm_list else None,
            "gm_actual": gm_list[0] if gm_list else None,
            "pm_list": pm_list, "gm_list": gm_list, "wgc": wgc, "wpc": wpc}


def simulate_step(candidate: dict, num_plant, den_plant, w_grid):
    """п.19-22: переходный процесс замкнутой системы и фактические показатели."""
    duration = min(SIM_T_MAX, max(8.0, 15.0 / candidate["eta"]))
    t = make_time_grid(candidate["poles"], duration)
    y = safe_tf_response(signal.step, candidate["num"], candidate["den"], t)
    y_inf = final_value_of(candidate["num"], candidate["den"])
    y_final, ts, os_pct, truncated = compute_step_metrics(t, y, y_inf=y_inf)
    margins = estimate_margins(num_plant, den_plant, candidate["kp"],
                               candidate["ki"], candidate["kd"], w_grid)
    candidate.update(t=t, y=y, horizon=duration, settling=ts, overshoot=os_pct,
                     final=y_final, truncated=truncated, **margins)


# ---------------------------------------------------------------------------
# Синтез
# ---------------------------------------------------------------------------
def synthesize_pid(num, den, phase_margin_deg=45.0, lam=2.0, c1=1.0,
                   w_min=1e-2, w_max=1e2, w_count=200, timer=None):
    """Частотно-аналитический синтез ПИД по сетке частот запаса."""
    validate_inputs(w_min, w_max, w_count, phase_margin_deg, lam, c1)
    tm = timer if timer is not None else NoTimer()
    num_arr, den_arr = clean_poly(num), clean_poly(den)
    ki, k0 = integral_gain(num_arr, den_arr, c1)

    with tm.stage("Синтез: сетка ω_z, Гурвиц, спектральные оценки (п.9-14)"):
        w = np.logspace(np.log10(w_min), np.log10(w_max), int(w_count))
        jw = 1j * w
        W = np.polyval(num_arr, jw) / np.polyval(den_arr, jw)
        amp = np.abs(W)
        theta = np.deg2rad(-180.0 + phase_margin_deg) - np.unwrap(np.angle(W))
        with np.errstate(divide="ignore", invalid="ignore"):
            kp_arr = np.cos(theta) / (lam * amp)
            kd_arr = (np.sin(theta) / (lam * amp) + ki / w) / w

        ok = np.zeros(len(w), dtype=bool)
        t_lo = np.full(len(w), np.nan)
        t_up = np.full(len(w), np.nan)
        s_est = np.full(len(w), np.nan)

        candidates = []
        for idx, (omega, kp, kd) in enumerate(zip(w, kp_arr, kd_arr)):
            kp_f, kd_f = float(kp), float(kd)
            if not (np.isfinite(kp_f) and np.isfinite(kd_f)):
                continue
            cn, cd = closed_loop(num_arr, den_arr, kp_f, float(ki), kd_f)
            h_ok, h_minors, h_verdict = hurwitz_check(cd)
            if not h_ok:
                continue
            metrics = spectral_metrics(cd)
            if metrics is None:
                continue
            metrics.update(omega=float(omega), kp=kp_f, ki=float(ki), kd=kd_f,
                           num=cn, den=cd, hurwitz_ok=h_ok,
                           hurwitz_minors=h_minors, hurwitz_verdict=h_verdict)
            candidates.append(metrics)
            ok[idx] = True
            t_lo[idx] = metrics["t_lower"]
            t_up[idx] = metrics["t_upper"]
            s_est[idx] = metrics["sigma_est"]

        if not candidates:
            raise ValueError(
                "Устойчивые решения ПИД-регулятора не найдены.\n"
                "Проверьте φ_z, λ, диапазон частот и c1. Помните: свободный член замкнутого\n"
                "полинома D(0) = A(0)/c1, и все его коэффициенты должны быть одного знака."
            )
        best_time = min(candidates, key=lambda x: (x["t_upper"], x["sigma_est"]))
        best_os = min(candidates, key=lambda x: (round(x["sigma_est"], 9), x["t_upper"]))

    with tm.stage("Моделирование оптимумов и запасы устойчивости (п.15-24)"):
        simulate_step(best_time, num_arr, den_arr, w)
        simulate_step(best_os, num_arr, den_arr, w)

    curves = {"w": w, "kp": kp_arr, "kd": kd_arr, "t_lower": t_lo,
              "t_upper": t_up, "sigma_est": s_est, "ok": ok}
    return w, W, len(candidates), best_time, best_os, candidates, curves


def run_analysis(num, den, pm=45.0, lam=2.0, c1=1.0,
                 w_min=0.01, w_max=100.0, w_count=200, repeat=1):
    """Полный расчёт объекта с хронометражем по этапам и учётом памяти ЭВМ."""
    validate_inputs(w_min, w_max, w_count, pm, lam, c1)
    num_c, den_c = clean_poly(num), clean_poly(den)
    runs, data = [], None
    for _ in range(max(1, int(repeat))):
        rss_before = process_rss_bytes()
        timer = StageTimer()
        tracemalloc.start()
        try:
            with timer.stage("Объект: частотные и временные характеристики (п.1-8)"):
                w = np.logspace(np.log10(w_min), np.log10(w_max), int(w_count))
                plant = analyze_plant(num_c, den_c, w)
            _, _, count, bt, bo, candidates, curves = synthesize_pid(
                num_c, den_c, phase_margin_deg=pm, lam=lam, c1=c1,
                w_min=w_min, w_max=w_max, w_count=w_count, timer=timer)
            elapsed = timer.total
            cur_mem, peak_mem = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        rss_after = process_rss_bytes()
        runs.append(elapsed)
        data = {
            "num": num_c, "den": den_c, "w": w, "plant": plant, "count": count,
            "bt": bt, "bo": bo, "candidates": candidates, "curves": curves,
            "pm": pm, "lam": lam, "c1": c1,
            "elapsed": elapsed, "stages": dict(timer.stages),
            "cur_mem": cur_mem, "peak_mem": peak_mem,
            "rss_before": rss_before, "rss_after": rss_after,
            "rss_peak": process_peak_rss_bytes(),
            "runs": list(runs), "env": environment_info(),
            "same_opt": abs(bt["omega"] - bo["omega"]) <= 1e-9 * max(1.0, abs(bt["omega"])),
        }
    return data


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------
def _f(value, spec=".4f", na="н/д"):
    if value is None:
        return na
    try:
        return format(float(value), spec)
    except Exception:
        return na


def format_report(title: str, data: dict) -> str:
    """Текстовый отчёт со всеми требованиями задания."""
    num, den, plant = data["num"], data["den"], data["plant"]
    bt, bo = data["bt"], data["bo"]
    status = "устойчив" if plant["stable"] else "неустойчив"
    if plant["stable"] and plant["settling"] is not None:
        plant_time = f"t_y={_f(plant['settling'], '.2f')} с, sigma={_f(plant['overshoot'], '.1f')} %"
    else:
        plant_time = "t_y и sigma не определены (объект неустойчив)"

    try:
        k0 = static_gain(num, den)
        kv_fact = bt["ki"] * k0
        gain_lines = [
            f"K = W(0) = {k0:.6g}",
            f"Ki = 1/(c1*K) = {bt['ki']:.6g} | Kv_факт = Ki*K = {kv_fact:.6g} "
            f"(задано 1/c1 = {1.0 / data['c1']:.6g})",
            f"D(0) = A(0)/c1 = {float(np.polyval(den, 0.0)) / data['c1']:.6g} "
            f"— знак всех коэффициентов замкнутого полинома должен совпадать с этим",
        ]
    except Exception as exc:
        gain_lines = [f"K = W(0): {exc}"]

    lines = [
        f"КУРСОВАЯ РАБОТА — СИНТЕЗ ПИД-РЕГУЛЯТОРА ({title})",
        "=" * 78,
        f"B(s) = {poly_to_str(num)} | A(s) = {poly_to_str(den)}",
        "Полюса объекта: " + ", ".join(f"{p.real:+.4f}{p.imag:+.4f}j" for p in plant["poles"]),
        f"Исходный объект: {status} | {plant_time}",
        f"Гурвиц A(s): {plant['h_verdict']}",
        f"Миноры Гурвица A(s): {format_minors(plant['h_minors'])}",
        f"Заданные показатели качества: phi_z={data['pm']} град, lambda={data['lam']}, c1={data['c1']}",
        *gain_lines,
        f"Допустимых устойчивых решений на сетке: {data['count']} из {len(data['w'])}",
        "",
    ]

    for label, c in [("Критерий 1 — минимум верхней оценки времени (min t_max)", bt),
                     ("Критерий 2 — минимум оценки перерегулирования (min sigma_est)", bo)]:
        pm_s = " / ".join(f"{v:.2f} град" for v in c.get("pm_list", [])) or "н/д"
        gm_s = " / ".join(f"{v:.3f}" for v in c.get("gm_list", [])) or "н/д"
        wgc_s = " / ".join(f"{v:.4f}" for v in c.get("wgc", [])) or "н/д"
        wpc_s = " / ".join(f"{v:.4f}" for v in c.get("wpc", [])) or "н/д"
        note = " [ВНИМАНИЕ: процесс не успел войти в полосу за горизонт]" if c.get("truncated") else ""
        lines += [
            "-" * 78,
            label,
            f"  omega_z = {c['omega']:.6f} рад/с",
            f"  Kp = {c['kp']:.6f}, Ki = {c['ki']:.6f}, Kd = {c['kd']:.6f}",
            f"  R(s)  = ({c['kd']:.4f}*s^2 + {c['kp']:.4f}*s + {c['ki']:.4f}) / s",
            f"  Wz(s) = ({poly_to_str(c['num'])}) / ({poly_to_str(c['den'])})",
            f"  Гурвиц (замкнутая): {c.get('hurwitz_verdict', 'н/д')}",
            f"  Миноры Гурвица замкнутого полинома: {format_minors(c.get('hurwitz_minors', []))}",
            f"  eta={c['eta']:.6g}, gamma={c['gamma']:.6g}, mu={c['mu']:.6g}",
            f"  Оценки: t_min={c['t_lower']:.4f} с, t_max={c['t_upper']:.4f} с, "
            f"sigma_оц={c['sigma_est']:.4f} %",
            f"  Фактические запасы: по фазе {pm_s} (на частотах {wgc_s}), "
            f"по амплитуде {gm_s} (на частотах {wpc_s})",
            f"  Моделирование: h(inf)={_f(c['final'])}, t_y={_f(c['settling'], '.3f')} с, "
            f"sigma={_f(c['overshoot'], '.2f')} %, горизонт={_f(c.get('horizon'), '.1f')} с{note}",
        ]
    if data.get("same_opt"):
        lines += ["-" * 78,
                  "ПРИМЕЧАНИЕ: оба критерия дали одинаковый регулятор. Для квадратного замкнутого",
                  "полинома минимумы 3/eta и exp(-pi/mu) достигаются на апериодической границе."]

    runs = data.get("runs", [data["elapsed"]])
    time_line = f"  Время расчёта (алгоритм): {data['elapsed']:.6f} с"
    if len(runs) > 1:
        time_line += (f" | прогонов {len(runs)}: среднее {np.mean(runs):.6f} с, "
                      f"мин {np.min(runs):.6f} с, макс {np.max(runs):.6f} с")
    rb, ra, rp = data.get("rss_before", 0), data.get("rss_after", 0), data.get("rss_peak", 0)
    lines += [
        "-" * 78,
        "ВЫЧИСЛИТЕЛЬНЫЕ РЕСУРСЫ (время и память ЭВМ)",
        time_line,
        "  Время по этапам:",
        *[f"    - {name}: {dt:.6f} с" for name, dt in data.get("stages", {}).items()],
        f"  Память ЭВМ (RSS процесса): до расчёта {rb / MIB:.2f} МиБ, после {ra / MIB:.2f} МиБ, "
        f"прирост {(ra - rb) / MIB:+.2f} МиБ, пик процесса {rp / MIB:.2f} МиБ",
        f"  Память Python (tracemalloc): текущая {data['cur_mem'] / 1024:.2f} КБ, "
        f"пиковая {data['peak_mem'] / 1024:.2f} КБ",
        f"  Среда исполнения: {data.get('env', environment_info())}",
    ]
    if data.get("export_s") is not None:
        lines.append(f"  Выгрузка отчёта и графиков: {data['export_s']:.6f} с "
                     f"(полное время {data['elapsed'] + data['export_s']:.6f} с)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Графика
# ---------------------------------------------------------------------------
def apply_mpl_theme(dark: bool):
    """Единая палитра matplotlib: иначе часть подписей остаётся тёмной на тёмном."""
    if dark:
        p = DARK_THEME
        matplotlib.rcParams.update({
            "figure.facecolor": p["bg"], "axes.facecolor": p["plot_bg"],
            "savefig.facecolor": p["bg"], "text.color": p["fg"],
            "axes.labelcolor": p["fg"], "axes.edgecolor": p["border"],
            "axes.titlecolor": p["fg"], "xtick.color": p["fg"], "ytick.color": p["fg"],
            "grid.color": p["grid"], "legend.facecolor": p["card"],
            "legend.edgecolor": p["border"], "legend.labelcolor": p["fg"], "font.size": 9,
        })
    else:
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)


def _setup_x_axis(ax, x_values, label="Частота ω, рад/с"):
    """Лог-ось только при широком диапазоне; иначе линейная — подписи не наслаиваются."""
    xv = np.asarray(x_values, dtype=float)
    xv = xv[np.isfinite(xv) & (xv > 0)]
    span = (np.log10(xv.max()) - np.log10(xv.min())) if len(xv) > 1 else 0.0
    if span >= 1.5:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
        ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10.0))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xscale("linear")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel(label)


def _smart_y(ax, values, positive_only=False):
    """Сжимает ось Y, если значения различаются на порядки."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return
    if positive_only:
        vp = v[v > 0]
        if len(vp) > 1 and vp.max() / vp.min() > 100.0:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
        return
    nz = np.abs(v[v != 0])
    med = float(np.median(nz)) if len(nz) else 1.0
    if np.max(np.abs(v)) > 50.0 * max(med, 1e-12):
        ax.set_yscale("symlog", linthresh=max(med, 1e-6))
        ax.yaxis.set_minor_formatter(NullFormatter())


def _style_axis(ax, dark: bool):
    p = ACTIVE_PALETTE
    if ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    if dark:
        ax.set_facecolor(p["plot_bg"])
        ax.tick_params(colors=p["fg"], which="both", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(p["border"])
        ax.xaxis.label.set_color(p["fg"])
        ax.yaxis.label.set_color(p["fg"])
        ax.title.set_color(p["fg"])
        ax.xaxis.get_offset_text().set_color(p["fg"])
        ax.yaxis.get_offset_text().set_color(p["fg"])
        ax.grid(True, which="major", color=p["grid"], alpha=0.6, linewidth=0.7)
    else:
        ax.grid(True, which="major", alpha=0.4)


def _style_figure(fig, dark: bool):
    p = ACTIVE_PALETTE
    fig.patch.set_facecolor(p["bg"] if dark else "#ffffff")
    if fig._suptitle is not None:
        fig._suptitle.set_color(p["fg"] if dark else "#111827")


def _style_legend(leg, dark: bool):
    if leg is None:
        return
    p = ACTIVE_PALETTE
    if dark:
        leg.get_frame().set_facecolor(p["card"])
        leg.get_frame().set_edgecolor(p["border"])
        for txt in leg.get_texts():
            txt.set_color(p["fg"])


def build_figures(title: str, data: dict, dark: bool = True, show_open: bool = False):
    """Четыре фигуры: частотные характеристики, реакция объекта, синтез, переходный процесс."""
    apply_mpl_theme(dark)
    p = DARK_THEME if dark else LIGHT_THEME
    c_line, c_opt1, c_opt2 = p["c1"], p["c3"], p["c2"]
    c_ref, c_bad = p["muted"], p["c4"]
    w, plant = data["w"], data["plant"]
    bt, bo, curves = data["bt"], data["bo"], data["curves"]

    # --- 1. Частотные характеристики объекта (п.3-4) ---
    fig_freq = Figure(figsize=(11.0, 7.2), dpi=100)
    specs = [
        (231, plant["P"], "ВЧХ — вещественная часть", "Re W(jω)"),
        (232, plant["Q"], "МЧХ — мнимая часть", "Im W(jω)"),
        (233, plant["A"], "АЧХ — модуль (усиление)", "|W(jω)|"),
        (234, plant["phi_deg"], "ФЧХ — фаза", "фаза, град"),
        (235, plant["L_db"], "ЛАЧХ — модуль в децибелах", "20lg|W|, дБ"),
        (236, plant["Phi_log"], "ЛФЧХ — логарифм фазы", "lg|φ|"),
    ]
    for pos, arr, ttl, ylab in specs:
        ax = fig_freq.add_subplot(pos)
        ax.plot(w, arr, color=c_line, linewidth=1.6)
        _setup_x_axis(ax, w)
        ax.set_title(ttl, fontsize=10)
        ax.set_ylabel(ylab)
        _style_axis(ax, dark)
    fig_freq.suptitle(f"Частотные характеристики объекта — {title}")
    _style_figure(fig_freq, dark)
    fig_freq.tight_layout()

    # --- 2. Реакция объекта во времени (п.5-6) ---
    fig_time = Figure(figsize=(10.5, 4.8), dpi=100)
    ax_w = fig_time.add_subplot(121)
    ax_w.plot(plant["t"], plant["w_t"], color=c_line, linewidth=1.8)
    ax_w.set_title("Реакция на импульс — w(t)", fontsize=10)
    ax_w.set_xlabel("Время t, с")
    ax_w.set_ylabel("w(t)")
    _style_axis(ax_w, dark)
    ax_h = fig_time.add_subplot(122)
    ax_h.plot(plant["t"], plant["h_t"], color=c_opt2, linewidth=1.8)
    ax_h.set_title("Реакция на ступеньку — h(t)", fontsize=10)
    ax_h.set_xlabel("Время t, с")
    ax_h.set_ylabel("h(t)")
    _style_axis(ax_h, dark)
    if not plant["stable"]:
        for ax in (ax_w, ax_h):
            ax.annotate("объект неустойчив: выход растёт ↗", xy=(0.98, 0.96),
                        xycoords="axes fraction", ha="right", va="top", fontsize=8, color=c_bad)
    fig_time.suptitle(f"Объект без регулятора: поведение во времени — {title}")
    _style_figure(fig_time, dark)
    fig_time.tight_layout()

    # --- 3. Коэффициенты регулятора и оценки качества (п.11-14) ---
    cw, ok = curves["w"], curves["ok"]
    fig_syn = Figure(figsize=(11.0, 7.0), dpi=100)

    ax_kp = fig_syn.add_subplot(221)
    ax_kp.plot(cw, curves["kp"], color=c_ref, linewidth=1.0, alpha=0.8, label="все частоты")
    ax_kp.scatter(cw[ok], curves["kp"][ok], s=12, color=c_line, label="устойчивые варианты")
    ax_kp.scatter([bt["omega"], bo["omega"]], [bt["kp"], bo["kp"]], s=70,
                  color=[c_opt1, c_opt2], zorder=5, label="выбранные оптимумы")
    _setup_x_axis(ax_kp, cw, "Частота запаса ω_z, рад/с")
    _smart_y(ax_kp, curves["kp"])
    ax_kp.set_title("Коэффициент Kп от частоты запаса", fontsize=10)
    ax_kp.set_ylabel("Kп")
    _style_axis(ax_kp, dark)
    _style_legend(ax_kp.legend(fontsize=7), dark)

    ax_kd = fig_syn.add_subplot(222)
    ax_kd.plot(cw, curves["kd"], color=c_ref, linewidth=1.0, alpha=0.8, label="все частоты")
    ax_kd.scatter(cw[ok], curves["kd"][ok], s=12, color=c_line, label="устойчивые варианты")
    ax_kd.scatter([bt["omega"], bo["omega"]], [bt["kd"], bo["kd"]], s=70,
                  color=[c_opt1, c_opt2], zorder=5, label="выбранные оптимумы")
    _setup_x_axis(ax_kd, cw, "Частота запаса ω_z, рад/с")
    _smart_y(ax_kd, curves["kd"])
    ax_kd.set_title("Коэффициент Kд от частоты запаса", fontsize=10)
    ax_kd.set_ylabel("Kд")
    _style_axis(ax_kd, dark)
    _style_legend(ax_kd.legend(fontsize=7), dark)

    ax_t = fig_syn.add_subplot(223)
    ax_t.plot(cw, curves["t_lower"], color=c_opt2, linewidth=1.4, label="нижняя оценка 3/γ")
    ax_t.plot(cw, curves["t_upper"], color=c_opt1, linewidth=1.6, label="верхняя оценка 3/η")
    ax_t.scatter([bt["omega"]], [bt["t_upper"]], s=70, color=c_opt1, zorder=5,
                 label="минимум верхней оценки")
    _setup_x_axis(ax_t, cw, "Частота запаса ω_z, рад/с")
    _smart_y(ax_t, np.concatenate([curves["t_lower"], curves["t_upper"]]), positive_only=True)
    ax_t.set_title("Оценка времени переходного процесса", fontsize=10)
    ax_t.set_ylabel("время, с")
    _style_axis(ax_t, dark)
    _style_legend(ax_t.legend(fontsize=7), dark)

    ax_s = fig_syn.add_subplot(224)
    ax_s.plot(cw, curves["sigma_est"], color=c_bad, linewidth=1.5, label="оценка перерегулирования")
    ax_s.scatter([bo["omega"]], [bo["sigma_est"]], s=70, color=c_opt2, zorder=5,
                 label="минимум оценки")
    _setup_x_axis(ax_s, cw, "Частота запаса ω_z, рад/с")
    ax_s.set_title("Оценка перерегулирования", fontsize=10)
    ax_s.set_ylabel("σ_оц, %")
    _style_axis(ax_s, dark)
    _style_legend(ax_s.legend(fontsize=7), dark)

    fig_syn.suptitle(f"Подбор коэффициентов и оценки качества — {title} "
                     f"(устойчивых вариантов: {data['count']})")
    _style_figure(fig_syn, dark)
    fig_syn.tight_layout()

    # --- 4. Переходный процесс с регулятором: уставка и выход системы ---
    fig_cl = Figure(figsize=(11.0, 5.2), dpi=100)
    panels = [(bt, "Критерий 1: минимум времени"), (bo, "Критерий 2: минимум перерегулирования")]
    for k, (c, ttl) in enumerate(panels, start=1):
        ax = fig_cl.add_subplot(1, 2, k)
        t_end = float(c["t"][-1])
        ax.plot(c["t"], np.ones_like(c["t"]), color=c_ref, linestyle="-.", linewidth=1.6,
                label="Заданное значение (уставка = 1)")
        ax.axhspan(0.95, 1.05, color=c_line, alpha=0.13, label="Допуск ±5 %")
        if show_open:
            t_cmp = make_time_grid(c["poles"], t_end)
            y_open = plant_step_response(data["num"], data["den"], t_cmp)
            if np.any(np.isfinite(y_open)):
                ax.plot(t_cmp, y_open, color=c_bad, linewidth=1.4, linestyle=":",
                        label="Объект без регулятора")
        ax.plot(bt["t"], bt["y"], color=c_opt1, linewidth=2.0,
                label=f"Система, критерий 1: t_y={_f(bt['settling'], '.2f')} с, "
                      f"σ={_f(bt['overshoot'], '.1f')} %")
        ax.plot(bo["t"], bo["y"], color=c_opt2, linewidth=1.8, linestyle="--",
                label=f"Система, критерий 2: t_y={_f(bo['settling'], '.2f')} с, "
                      f"σ={_f(bo['overshoot'], '.1f')} %")
        ts = c.get("settling") or 0.0
        if 0.0 < ts < t_end:
            ax.axvline(ts, color=c_opt1 if k == 1 else c_opt2, linestyle=":", linewidth=1.1)
        ys = []
        for cc in (bt, bo):
            mask = cc["t"] <= t_end
            if np.any(mask):
                ys.append(cc["y"][mask])
        ys = np.concatenate(ys) if ys else np.array([0.0, 1.0])
        ys = ys[np.isfinite(ys)]
        lo, hi = (float(np.min(ys)), float(np.max(ys))) if len(ys) else (0.0, 1.5)
        pad = 0.12 * max(1e-3, hi - lo)
        ax.set_ylim(min(lo - pad, -0.05), max(hi + pad, 1.15))
        ax.set_xlim(0.0, t_end)
        ax.set_title(f"{ttl}\nω_z = {c['omega']:.4g} рад/с", fontsize=9)
        ax.set_xlabel("Время t, с")
        ax.set_ylabel("Выход y(t)")
        _style_axis(ax, dark)
        _style_legend(ax.legend(fontsize=7, loc="best"), dark)
        if show_open and not plant["stable"]:
            ax.annotate("без регулятора выход растёт ↗", xy=(0.98, 0.03),
                        xycoords="axes fraction", ha="right", va="bottom",
                        fontsize=7, color=c_bad)
    sup = f"Переходный процесс с ПИД-регулятором — {title}"
    if data.get("same_opt"):
        sup += " (оба критерия дали одинаковый регулятор)"
    fig_cl.suptitle(sup, fontsize=11)
    _style_figure(fig_cl, dark)
    fig_cl.tight_layout()

    return {"freq": fig_freq, "time": fig_time, "synth": fig_syn, "closed": fig_cl}


def build_summary_rows(title: str, data: dict) -> list:
    try:
        k0 = static_gain(data["num"], data["den"])
    except Exception:
        k0 = float("nan")
    stages_str = "; ".join(f"{k}={v:.6f} с" for k, v in data.get("stages", {}).items())
    rb, ra = data.get("rss_before", 0), data.get("rss_after", 0)
    rows = []
    for crit, c in [("min t", data["bt"]), ("min sigma", data["bo"])]:
        rows.append(asdict(SummaryRow(
            object_name=title, criterion=crit, omega_z=c["omega"],
            kp=c["kp"], ki=c["ki"], kd=c["kd"], static_gain_k=k0, kv_fact=c["ki"] * k0,
            t_min_est=c["t_lower"], t_max_est=c["t_upper"], sigma_est_pct=c["sigma_est"],
            settling_sim_s=c["settling"] if c["settling"] is not None else float("nan"),
            overshoot_sim_pct=c["overshoot"] if c["overshoot"] is not None else float("nan"),
            final_value=c["final"] if c["final"] is not None else float("nan"),
            horizon_s=c.get("horizon", float("nan")),
            settling_reached=not c.get("truncated", False),
            phase_crossings=" / ".join(f"{v:.3f}" for v in c.get("pm_list", [])) or "н/д",
            gain_crossings=" / ".join(f"{v:.3f}" for v in c.get("gm_list", [])) or "н/д",
            elapsed_s=data["elapsed"], stages_s=stages_str,
            cur_mem_kib=data["cur_mem"] / 1024.0, peak_mem_kib=data["peak_mem"] / 1024.0,
            rss_start_mib=rb / MIB, rss_end_mib=ra / MIB, rss_delta_mib=(ra - rb) / MIB,
            rss_peak_mib=data.get("rss_peak", 0) / MIB,
            environment=data.get("env", environment_info()),
        )))
    return rows


def save_bundle_files(out_prefix: Path, title: str, data: dict,
                      dark: bool = True, show_open: bool = False):
    """Выгрузка пакета результатов; время выгрузки учитывается отдельным этапом."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    figs = build_figures(title, data, dark=dark, show_open=show_open)
    for key, fig in figs.items():
        fig.savefig(f"{out_prefix}_{key}.png", dpi=150)
    rows = build_summary_rows(title, data)
    with open(f"{out_prefix}_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    Path(f"{out_prefix}_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    data["export_s"] = time.perf_counter() - t0
    out_prefix.with_suffix(".txt").write_text(format_report(title, data), encoding="utf-8")


def open_in_file_manager(path: str):
    target = os.path.abspath(path)
    folder = target if os.path.isdir(target) else os.path.dirname(target)
    system = platform.system()
    try:
        if system == "Windows":
            if os.path.isfile(target):
                subprocess.Popen(["explorer", "/select,", target])
            else:
                os.startfile(folder)  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(["open", "-R", target] if os.path.isfile(target) else ["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
    except Exception:
        pass


def set_windows_titlebar_dark(root: tk.Tk, dark: bool):
    if platform.system() != "Windows":
        return
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Графический интерфейс
# ---------------------------------------------------------------------------
class PidApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1380x900")
        self.root.minsize(1120, 720)
        self.last_data = None
        self.last_title = ""
        self.last_saved_dir = None
        self.dark_var = tk.BooleanVar(value=True)
        self.open_folder_var = tk.BooleanVar(value=True)
        self.show_open_var = tk.BooleanVar(value=False)   # объект без регулятора на графике
        self._text_widgets = []
        self._tooltips = []
        self._status_label = None
        self._left_canvas = None
        self._build_ui()
        self._apply_theme()
        self._load_example()

    # ---------- тема ----------
    def _apply_theme(self):
        dark = self.dark_var.get()
        ACTIVE_PALETTE.update(DARK_THEME if dark else LIGHT_THEME)
        p = ACTIVE_PALETTE
        bg, panel, hover = p["bg"], p["panel"], p["hover"]
        fg, muted, accent = p["fg"], p["muted"], p["accent"]
        border, inp = p["border"], p["input_bg"]

        self.root.configure(bg=bg)
        set_windows_titlebar_dark(self.root, dark)
        if self._left_canvas is not None:
            self._left_canvas.configure(bg=bg)
        self.root.option_add("*TCombobox*Listbox.background", inp)
        self.root.option_add("*TCombobox*Listbox.foreground", fg)
        self.root.option_add("*TCombobox*Listbox.selectBackground", accent)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=bg, foreground=fg, bordercolor=border, troughcolor=panel)
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("TCheckbutton", background=bg, foreground=fg,
                        indicatorbackground=inp, indicatorforeground=accent)
        style.map("TCheckbutton", background=[("active", bg), ("selected", bg)],
                  foreground=[("active", fg), ("disabled", muted)],
                  indicatorbackground=[("active", hover), ("selected", accent)])
        style.configure("TButton", background=panel, foreground=fg, bordercolor=border, padding=5)
        style.map("TButton", background=[("active", accent)], foreground=[("active", "#ffffff")])
        style.configure("TEntry", fieldbackground=inp, foreground=fg, insertcolor=fg)
        style.map("TEntry", fieldbackground=[("focus", panel)])
        style.configure("TCombobox", fieldbackground=inp, foreground=fg, background=panel,
                        arrowcolor=fg, selectbackground=accent, selectforeground="#ffffff")
        style.map("TCombobox", fieldbackground=[("readonly", inp), ("active", hover)],
                  foreground=[("readonly", fg)], selectbackground=[("readonly", accent)],
                  selectforeground=[("readonly", "#ffffff")])
        style.configure("TNotebook", background=bg, bordercolor=border)
        style.configure("TNotebook.Tab", background=panel, foreground=muted, padding=[10, 5])
        style.map("TNotebook.Tab", background=[("selected", accent), ("active", hover)],
                  foreground=[("selected", "#ffffff"), ("active", fg)])
        style.configure("Vertical.TScrollbar", background=panel, troughcolor=bg,
                        bordercolor=border, arrowcolor=fg)
        if self._status_label is not None:
            self._status_label.configure(foreground=accent)
        for tw in self._text_widgets:
            tw.configure(bg=panel, fg=fg, insertbackground=fg,
                         selectbackground=accent, selectforeground="#ffffff")
        if self.last_data is not None:
            self._render_graphs()

    # ---------- построение окна ----------
    def _make_text(self, parent, content=None, readonly=False):
        frame = ttk.Frame(parent)
        txt = tk.Text(frame, wrap=tk.WORD, font=("Consolas", 10), relief=tk.FLAT, padx=8, pady=8)
        sb = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        if content:
            txt.insert("1.0", content)
        if readonly:
            txt.configure(state="disabled")
        self._text_widgets.append(txt)
        return frame, txt

    def _build_ui(self):
        outer = ttk.Frame(self.root)
        outer.pack(side=tk.LEFT, fill=tk.Y)
        canvas = tk.Canvas(outer, width=330, highlightthickness=0, bd=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left = ttk.Frame(canvas, padding=10)
        win_id = canvas.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        self._left_canvas = canvas

        def _wheel(event):
            canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

        def _up(_e):
            canvas.yview_scroll(-1, "units")

        def _down(_e):
            canvas.yview_scroll(1, "units")

        def _bind_wheel(_e):
            canvas.bind_all("<MouseWheel>", _wheel)
            canvas.bind_all("<Button-4>", _up)
            canvas.bind_all("<Button-5>", _down)

        def _unbind_wheel(_e):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                canvas.unbind_all(seq)

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)

        right = ttk.Frame(self.root, padding=6)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Параметры синтеза", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.example_var = tk.StringVar(value=OBJECTS[0][0])
        combo = ttk.Combobox(left, textvariable=self.example_var,
                             values=[x[0] for x in OBJECTS], state="readonly", width=30)
        combo.pack(fill=tk.X, pady=5)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._load_example())
        self._tooltips.append(Tooltip(combo, FIELD_HINTS["example"]))

        self.num_entry = self._field(left, "Числитель B(s)", "2.5", "num")
        self.den_entry = self._field(left, "Знаменатель A(s)", "0.8 1", "den")
        self.pm_entry = self._field(left, "Запас по фазе φ_z, град.", "45", "pm")
        self.lam_entry = self._field(left, "Запас по амплитуде λ", "2", "lam")
        self.c1_entry = self._field(left, "Коэф. скоростной ошибки c1", "1", "c1")
        self.wmin_entry = self._field(left, "ω_min, рад/с", "0.01", "wmin")
        self.wmax_entry = self._field(left, "ω_max, рад/с", "100", "wmax")
        self.wcnt_entry = self._field(left, "Число точек ω", "200", "wcnt")

        lbl_ki = ttk.Label(left, text="Ki = 1/(W(0)·c1) — по п.9–10 задания",
                           wraplength=290, justify=tk.LEFT)
        lbl_ki.pack(anchor="w", pady=(8, 2))
        self._tooltips.append(Tooltip(lbl_ki, FIELD_HINTS["c1"] + "\n\n" + FIELD_HINTS["omega"]))

        cb_dark = ttk.Checkbutton(left, text="Тёмная тема", variable=self.dark_var,
                                  command=self._apply_theme)
        cb_dark.pack(anchor="w", pady=2)
        self._tooltips.append(Tooltip(cb_dark, FIELD_HINTS["dark"]))

        cb_open = ttk.Checkbutton(left, text="Открывать папку после сохранения",
                                  variable=self.open_folder_var)
        cb_open.pack(anchor="w", pady=(2, 2))
        self._tooltips.append(Tooltip(cb_open, FIELD_HINTS["open"]))

        cb_show_open = ttk.Checkbutton(left, text="Показывать объект без регулятора",
                                       variable=self.show_open_var, command=self._render_graphs)
        cb_show_open.pack(anchor="w", pady=(0, 8))
        self._tooltips.append(Tooltip(cb_show_open, FIELD_HINTS["show_open"]))

        btn_run = ttk.Button(left, text="Выполнить синтез", command=self.run_synthesis)
        btn_run.pack(fill=tk.X, pady=3)
        self._tooltips.append(Tooltip(btn_run, FIELD_HINTS["run"]))
        btn_save = ttk.Button(left, text="Сохранить пакет (TXT + PNG)", command=self.save_bundle)
        btn_save.pack(fill=tk.X, pady=3)
        self._tooltips.append(Tooltip(btn_save, FIELD_HINTS["save"]))
        self.open_dir_btn = ttk.Button(left, text="Открыть расположение",
                                       command=self.open_last_dir, state="disabled")
        self.open_dir_btn.pack(fill=tk.X, pady=3)
        self._tooltips.append(Tooltip(self.open_dir_btn, FIELD_HINTS["opendir"]))
        ttk.Button(left, text="Справка", command=lambda: self.tabs.select(2)).pack(
            fill=tk.X, pady=(10, 3))

        self.status_var = tk.StringVar(value="Готово к расчёту. Наведите курсор на поле — "
                                             "появится расшифровка переменной.")
        self._status_label = ttk.Label(left, textvariable=self.status_var, wraplength=290)
        self._status_label.pack(anchor="w", pady=10)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        res_frame, self.text_tab = self._make_text(self.tabs)
        self.tabs.add(res_frame, text="Результаты расчёта")
        self.graph_tabs = ttk.Notebook(self.tabs)
        self.tabs.add(self.graph_tabs, text="Графики")
        self.plot_frames = {}
        for key, label in GRAPH_TABS:
            frame = ttk.Frame(self.graph_tabs)
            self.graph_tabs.add(frame, text=label)
            self.plot_frames[key] = frame
        help_frame, _ = self._make_text(self.tabs, INSTRUCTION_TEXT, readonly=True)
        self.tabs.add(help_frame, text="Справка")

    def _field(self, parent, label: str, default: str, hint_key: str = ""):
        lbl = ttk.Label(parent, text=label)
        lbl.pack(anchor="w", pady=(4, 0))
        entry = ttk.Entry(parent)
        entry.insert(0, default)
        entry.pack(fill=tk.X, pady=(0, 2))
        hint = FIELD_HINTS.get(hint_key, "")
        if hint:
            self._tooltips += [Tooltip(lbl, hint), Tooltip(entry, hint)]
        return entry

    def _load_example(self):
        name = self.example_var.get()
        if name in EXAMPLES:
            num, den = EXAMPLES[name]
            self.num_entry.delete(0, tk.END)
            self.num_entry.insert(0, " ".join(str(x) for x in num))
            self.den_entry.delete(0, tk.END)
            self.den_entry.insert(0, " ".join(str(x) for x in den))

    # ---------- расчёт ----------
    def run_synthesis(self):
        try:
            num = parse_coeffs(self.num_entry.get())
            den = parse_coeffs(self.den_entry.get())
            pm = float(self.pm_entry.get().replace(",", "."))
            lam = float(self.lam_entry.get().replace(",", "."))
            c1 = float(self.c1_entry.get().replace(",", "."))
            w_min = float(self.wmin_entry.get().replace(",", "."))
            w_max = float(self.wmax_entry.get().replace(",", "."))
            w_count = int(float(self.wcnt_entry.get().replace(",", ".")))
            self.status_var.set("Расчёт...")
            self.root.update_idletasks()
            self.last_data = run_analysis(num, den, pm=pm, lam=lam, c1=c1,
                                          w_min=w_min, w_max=w_max, w_count=w_count)
            self.last_title = self.example_var.get()
            self.text_tab.delete("1.0", tk.END)
            self.text_tab.insert("1.0", format_report(self.last_title, self.last_data))
            self._render_graphs()
            d = self.last_data
            self.status_var.set(
                f"Готово: {d['count']} решений, {d['elapsed']:.4f} с, "
                f"RSS {d['rss_after'] / MIB:.1f} МиБ "
                f"({(d['rss_after'] - d['rss_before']) / MIB:+.1f} МиБ)."
                + (" Оба критерия совпали." if d["same_opt"] else ""))
        except Exception as exc:
            messagebox.showerror("Ошибка расчёта", str(exc))
            self.status_var.set(f"Ошибка: {exc}")

    def _paint_toolbar(self, toolbar):
        p = ACTIVE_PALETTE
        try:
            toolbar.configure(background=p["panel"])
        except Exception:
            pass
        for child in toolbar.winfo_children():
            for kwargs in ({"background": p["panel"], "foreground": p["fg"],
                            "activebackground": p["hover"], "activeforeground": p["fg"],
                            "highlightthickness": 0},
                           {"background": p["panel"], "foreground": p["fg"]},
                           {"background": p["panel"]}):
                try:
                    child.configure(**kwargs)
                    break
                except Exception:
                    continue

    def _render_graphs(self):
        if not HAS_MPL_GUI or self.last_data is None:
            return
        figs = build_figures(self.last_title, self.last_data,
                             dark=self.dark_var.get(), show_open=self.show_open_var.get())
        for key, frame in self.plot_frames.items():
            for child in frame.winfo_children():
                child.destroy()
            canvas = FigureCanvasTkAgg(figs[key], master=frame)
            canvas.draw()
            try:
                toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
            except TypeError:
                toolbar = NavigationToolbar2Tk(canvas, frame)
            toolbar.update()
            self._paint_toolbar(toolbar)
            toolbar.pack(side=tk.TOP, fill=tk.X)
            canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    # ---------- сохранение ----------
    def save_bundle(self):
        if self.last_data is None:
            messagebox.showwarning("Нет данных", "Сначала выполните синтез.")
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить пакет результатов", defaultextension=".txt",
            initialfile="pid_report.txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        prefix = Path(path).with_suffix("")
        save_bundle_files(prefix, self.last_title, self.last_data,
                          dark=self.dark_var.get(), show_open=self.show_open_var.get())
        self.text_tab.delete("1.0", tk.END)
        self.text_tab.insert("1.0", format_report(self.last_title, self.last_data))
        self.last_saved_dir = str(prefix.parent)
        self.open_dir_btn.configure(state="normal")
        self.status_var.set(f"Сохранено в {prefix.parent}")
        if self.open_folder_var.get():
            open_in_file_manager(str(prefix.with_suffix(".txt")))

    def open_last_dir(self):
        if self.last_saved_dir:
            open_in_file_manager(self.last_saved_dir)


def main():
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--cli", action="store_true", help="Запуск без GUI")
    parser.add_argument("--all-examples", action="store_true", help="Просчитать все объекты OBJECTS")
    parser.add_argument("--num", default="2.5", help="Числитель B(s)")
    parser.add_argument("--den", default="0.8 1", help="Знаменатель A(s)")
    parser.add_argument("--out-dir", default="pid_output", help="Папка вывода")
    parser.add_argument("--pm", type=float, default=45.0, help="Запас по фазе, град.")
    parser.add_argument("--lam", type=float, default=2.0, help="Запас по амплитуде")
    parser.add_argument("--c1", type=float, default=1.0, help="Коэффициент скоростной ошибки c1")
    parser.add_argument("--w-min", type=float, default=0.01)
    parser.add_argument("--w-max", type=float, default=100.0)
    parser.add_argument("--w-count", type=int, default=200)
    parser.add_argument("--repeat", type=int, default=1,
                        help="Число прогонов на объект для усреднения времени расчёта")
    parser.add_argument("--show-open", action="store_true",
                        help="Показывать на графике переходного процесса объект без регулятора")
    parser.add_argument("--light", action="store_true", help="Светлая тема для PNG")
    args = parser.parse_args()

    if args.cli:
        validate_inputs(args.w_min, args.w_max, args.w_count, args.pm, args.lam, args.c1)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cases = ([(name, np.array(num, float), np.array(den, float)) for name, num, den in OBJECTS]
                 if args.all_examples else
                 [("Пользовательский объект", parse_coeffs(args.num), parse_coeffs(args.den))])
        all_rows = []
        for idx, (name, num, den) in enumerate(cases, 1):
            data = run_analysis(num, den, pm=args.pm, lam=args.lam, c1=args.c1,
                                w_min=args.w_min, w_max=args.w_max,
                                w_count=args.w_count, repeat=args.repeat)
            save_bundle_files(out_dir / f"obj_{idx}", name, data,
                              dark=not args.light, show_open=args.show_open)
            all_rows += build_summary_rows(name, data)
            print(f"[{idx}] {name}: {data['count']} решений, {data['elapsed']:.4f} с, "
                  f"RSS {data['rss_after'] / MIB:.1f} МиБ -> {out_dir / f'obj_{idx}.*'}")
        if len(cases) > 1:
            with open(out_dir / "all_objects_summary.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), delimiter=";")
                writer.writeheader()
                writer.writerows(all_rows)
            (out_dir / "all_objects_summary.json").write_text(
                json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "environment.txt").write_text(environment_info() + "\n", encoding="utf-8")
            print(f"Сводная таблица: {out_dir / 'all_objects_summary.csv'}")
        return

    root = tk.Tk()
    PidApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()