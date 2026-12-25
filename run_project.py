#!/usr/bin/env python3
"""
Единый скрипт запуска сборки, тестов и построения графиков/GIF одной командой.

Работает прямо из PowerShell, cmd или Linux-терминала: автоматически находит
vcvars64.bat на Windows, собирает heat3d_cuda.exe (или heat3d_cpu при --cpu-only),
запускает выбранный тест на 16 потоках CPU + GPU (CUDA v1/v2/v3) и сразу строит
все PNG-графики и GIF-анимацию.

Примеры:
    python run_project.py debug
    python run_project.py medium
    python run_project.py bench
    python run_project.py fine
    python run_project.py verify2d
    python run_project.py all
"""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


def find_vcvars64() -> Path | None:
    """
    Ищет скрипт инициализации окружения Visual Studio (vcvars64.bat) на Windows.

    Возвращает:
        Путь к vcvars64.bat или None, если Visual Studio не найдена.
    """
    candidates = [
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for p in candidates:
        path = Path(p)
        if path.exists():
            return path
    return None


def needs_rebuild(exe: Path, sources: list[Path], force: bool) -> bool:
    """
    Проверяет, нужно ли пересобирать исполняемый файл (если его нет, передан
    флаг --rebuild или один из исходников новее бинарника).

    Параметры:
        exe:     путь к исполняемому файлу;
        sources: список исходных файлов (.h, .cpp, .cu);
        force:   принудительная пересборка.
    Возвращает:
        True, если требуется сборка.
    """
    if force or not exe.exists():
        return True
    exe_mtime = exe.stat().st_mtime
    return any(src.exists() and src.stat().st_mtime > exe_mtime for src in sources)


def build_cuda(root: Path, arch: str, force: bool) -> Path:
    """
    Собирает CUDA-версию (heat3d_cuda.exe / heat3d_cuda) с автоматической
    подгрузкой vcvars64.bat на Windows.

    Параметры:
        root:  корневая папка проекта;
        arch:  архитектура GPU для nvcc (например, sm_120 для RTX 5070 Ti);
        force: принудительная пересборка.
    Возвращает:
        Путь к собранному исполняемому файлу.
    """
    is_win = platform.system() == "Windows"
    exe = root / ("heat3d_cuda.exe" if is_win else "heat3d_cuda")
    sources = [root / "heat3d.h", root / "heat3d_cpu.cpp", root / "heat3d_cuda.cu"]

    if not needs_rebuild(exe, sources, force):
        print(f"[Сборка] {exe.name} актуален, пересборка не требуется.")
        return exe

    print(f"[Сборка] Компиляция {exe.name} (arch={arch})...")
    if is_win:
        vcvars = find_vcvars64()
        if not vcvars:
            sys.exit("Ошибка: vcvars64.bat не найден. Установите Visual Studio C++ Build Tools.")
        cmd = (
            f'call "{vcvars}" >nul && '
            f'nvcc -O3 -std=c++17 -arch={arch} -allow-unsupported-compiler '
            f'-Xcompiler "/openmp /utf-8" heat3d_cuda.cu -o {exe.name}'
        )
        subprocess.run(cmd, cwd=root, shell=True, check=True)
    else:
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-Xcompiler", "-fopenmp",
             "heat3d_cuda.cu", "-o", exe.name],
            cwd=root, check=True
        )
    return exe


def build_cpu(root: Path, force: bool) -> Path:
    """
    Собирает CPU/OpenMP-версию (heat3d_cpu.exe / heat3d_cpu) через g++.

    Параметры:
        root:  корневая папка проекта;
        force: принудительная пересборка.
    Возвращает:
        Путь к собранному исполняемому файлу.
    """
    is_win = platform.system() == "Windows"
    exe = root / ("heat3d_cpu.exe" if is_win else "heat3d_cpu")
    sources = [root / "heat3d.h", root / "heat3d_cpu.cpp"]

    if not needs_rebuild(exe, sources, force):
        print(f"[Сборка] {exe.name} актуален, пересборка не требуется.")
        return exe

    print(f"[Сборка] Компиляция {exe.name} через g++...")
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-fopenmp", "heat3d_cpu.cpp", "-o", exe.name],
        cwd=root, check=True
    )
    return exe


def run_single_test(root: Path, exe: Path, test_name: str, threads: int, no_gif: bool) -> None:
    """
    Запускает один именованный тест и сразу строит все графики и GIF-анимацию.

    Параметры:
        root:      корневая папка проекта;
        exe:       путь к исполняемому файлу решателя;
        test_name: имя теста ("debug", "medium", "bench", "fine", "verify2d");
        threads:   число потоков OpenMP (по умолчанию 16);
        no_gif:    отключить генерацию GIF.
    """
    presets = {
        "debug":    (["--preset", "debug"], "results_debug"),
        "medium":   (["--preset", "medium"], "results_medium"),
        "bench":    (["--preset", "bench"], "results_bench"),
        "fine":     (["--preset", "fine"], "results_fine"),
        "verify2d": (["--preset", "debug", "--through-heater", "1", "--zbc", "2", "--beta", "1.0", "--tstop", "30"],
                     "results_verify2d"),
    }
    extra_args, outdir = presets[test_name]

    print(f"\n==================== ТЕСТ: {test_name.upper()} ====================")
    run_cmd = [str(exe), *extra_args, "--threads", str(threads), "--outdir", outdir]
    subprocess.run(run_cmd, cwd=root, check=True)

    plot_cmd = [sys.executable, str(root / "plot_heat3d.py"), "--outdir", outdir]
    if no_gif:
        plot_cmd.append("--no-gif")
    print(f"\n[Визуализация] Построение графиков и GIF для {outdir}...")
    subprocess.run(plot_cmd, cwd=root, check=True)


def main() -> None:
    """
    Точка входа скрипта-запускатора: разбирает аргументы, собирает проект
    и запускает выбранный тест (или серию 'all') с автоматическим построением графиков.
    """
    parser = argparse.ArgumentParser(
        description="Сборка, запуск 3D-тестов и генерация графиков/GIF одной командой"
    )
    parser.add_argument(
        "mode",
        choices=["debug", "medium", "bench", "fine", "verify2d", "all"],
        nargs="?",
        default="debug",
        help="Режим тестирования (по умолчанию: debug)"
    )
    parser.add_argument("--threads", type=int, default=16,
                        help="Число потоков CPU OpenMP (по умолчанию: 16)")
    parser.add_argument("--arch", type=str, default="sm_120",
                        help="CUDA-архитектура для nvcc (по умолчанию: sm_120 для RTX 5070 Ti)")
    parser.add_argument("--cpu-only", action="store_true",
                        help="Собрать и запустить только CPU/OpenMP-версию (без CUDA)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Принудительно пересобрать исполняемый файл")
    parser.add_argument("--no-gif", action="store_true",
                        help="Не генерировать GIF-анимацию")
    args = parser.parse_args()

    # Устанавливаем UTF-8 в консоли Windows для корректного отображения кириллицы
    if platform.system() == "Windows":
        os.system("chcp 65001 >nul")

    root = Path(__file__).resolve().parent
    exe = build_cpu(root, args.rebuild) if args.cpu_only else build_cuda(root, args.arch, args.rebuild)

    tests = ["debug", "medium", "bench", "fine"] if args.mode == "all" else [args.mode]
    for t in tests:
        run_single_test(root, exe, t, args.threads, args.no_gif)

    # Автоматически строим сводный график закономерностей по всем имеющимся папкам results_*
    bench_files = [b for b in root.glob("results_*/benchmarks.txt") if b.parent.name != "results_verify2d"]
    if len(bench_files) >= 1:
        print("\n[Итог] Построение сводного графика закономерностей (heat3d_summary.png)...")
        subprocess.run([sys.executable, str(root / "plot_heat3d.py"), "--summary"], cwd=root, check=True)


if __name__ == "__main__":
    main()