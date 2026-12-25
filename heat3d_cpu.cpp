#include "heat3d.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>

namespace fs = std::filesystem;

// ============================================================================
// ApplyPreset
// Применяет именованный пресет параметров сетки и времени моделирования:
//   - "debug"  : щадящая сетка (h=10 мм, t=40 с) для быстрой отладки;
//   - "medium" : средняя сетка (h=5 мм, t=40 с) для проверки графиков;
//   - "bench"  : плотная сетка (h=2.5 мм, t=40 с) для замеров ускорения;
//   - "fine"   : сверхплотная сетка (h=1.5 мм, t=25 с, >3 млн узлов).
// Параметры:
//   cfg         — изменяемая структура конфигурации пластины;
//   preset_name — имя пресета.
// ============================================================================
void ApplyPreset(Plate3DConfig& cfg, const std::string& preset_name) {
    cfg.preset = preset_name;
    if (preset_name == "debug") {
        cfg.h      = 10.0;
        cfg.depth  = 60.0;
        cfg.t_stop = 40.0;
    } else if (preset_name == "medium") {
        cfg.h      = 5.0;
        cfg.depth  = 60.0;
        cfg.t_stop = 40.0;
    } else if (preset_name == "bench") {
        cfg.h      = 2.5;
        cfg.depth  = 60.0;
        cfg.t_stop = 40.0;
    } else if (preset_name == "fine") {
        cfg.h      = 1.5;
        cfg.depth  = 60.0;
        cfg.t_stop = 25.0;
    }
}

// ============================================================================
// PrintUsage
// Выводит краткую справку по доступным флагам командной строки.
// Параметры:
//   prog — имя исполняемого файла (argv[0]).
// ============================================================================
static void PrintUsage(const char* prog) {
    std::cout
        << "Использование: " << prog << " [опции]\n"
        << "  --preset <debug|medium|bench|fine>  Пресет сетки (по умолчанию: debug)\n"
        << "  --h <мм>                            Шаг сетки h (переопределяет пресет)\n"
        << "  --lz <мм>                           Толщина пластины по Z (по умолчанию: 60)\n"
        << "  --heater-z <мм>                     Глубина встроенного нагревателя по Z (по умолчанию: 30)\n"
        << "  --through-heater <0|1>              1 = сквозной вырез по Z (как в 2D ЛР 1-2)\n"
        << "  --beta <1/мм>                       Коэффициент теплоотдачи ГУ III рода (по умолчанию: 0.004)\n"
        << "  --tstop <с>                         Время моделирования (с)\n"
        << "  --zbc <2|3>                         ГУ на гранях Z=0 и Z=Lz (2=адиабата, 3=конвекция)\n"
        << "  --threads <N>                       Число потоков OpenMP (0 = все доступные, по умолч. 16)\n"
        << "  --save <0|1>                        Сохранять срезы и .txt (по умолчанию: 1)\n"
        << "  --progress <0|1>                    Показывать прогресс-бар (по умолчанию: 1)\n"
        << "  --slice-stride <S>                  Шаг прореживания срезов (0 = авто)\n"
        << "  --time-stride <K>                   Шаг сохранения кадров, с (0 = авто)\n"
        << "  --outdir <папка>                    Директория для выходных файлов\n"
        << "  --help                              Показать эту справку\n";
}

// ============================================================================
// ParseCliArgs
// Разбирает аргументы командной строки и заполняет конфигурацию Plate3DConfig.
// Параметры:
//   argc, argv — стандартные аргументы функции main;
//   cfg        — заполняемая структура конфигурации.
// Возвращает:
//   true при успешном разборе; false при --help или ошибке аргументов.
// ============================================================================
bool ParseCliArgs(int argc, char* argv[], Plate3DConfig& cfg) {
    ApplyPreset(cfg, "debug");
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Ошибка: для флага " << flag << " не указано значение.\n";
                return false;
            }
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return false;
        } else if (arg == "--preset" && need_val(arg)) {
            ApplyPreset(cfg, argv[++i]);
        } else if (arg == "--h" && need_val(arg)) {
            cfg.h = std::stod(argv[++i]);
            cfg.preset = "custom";
        } else if (arg == "--lz" && need_val(arg)) {
            cfg.depth = std::stod(argv[++i]);
        } else if (arg == "--heater-z" && need_val(arg)) {
            cfg.heater_z_max = std::stod(argv[++i]);
        } else if (arg == "--through-heater" && need_val(arg)) {
            cfg.through_heater = (std::stoi(argv[++i]) != 0);
        } else if (arg == "--beta" && need_val(arg)) {
            cfg.beta = std::stod(argv[++i]);
        } else if (arg == "--tstop" && need_val(arg)) {
            cfg.t_stop = std::stod(argv[++i]);
        } else if (arg == "--zbc" && need_val(arg)) {
            cfg.z_faces_bc = std::stoi(argv[++i]);
        } else if (arg == "--threads" && need_val(arg)) {
            int thr = std::stoi(argv[++i]);
            cfg.num_threads = (thr <= 0) ? omp_get_max_threads() : thr;
        } else if (arg == "--save" && need_val(arg)) {
            cfg.save_output = (std::stoi(argv[++i]) != 0);
        } else if (arg == "--progress" && need_val(arg)) {
            cfg.show_progress = (std::stoi(argv[++i]) != 0);
        } else if (arg == "--slice-stride" && need_val(arg)) {
            cfg.spatial_stride = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--time-stride" && need_val(arg)) {
            cfg.time_stride = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--outdir" && need_val(arg)) {
            cfg.outdir = argv[++i];
        } else {
            std::cerr << "Неизвестный аргумент: " << arg << "\n";
            PrintUsage(argv[0]);
            return false;
        }
    }
    return true;
}

// ============================================================================
// IsInsideHeater3D
// Проверяет, принадлежит ли точка (x, y, z) встроенному нагревателю (ГУ I рода).
// В 3D-постановке нагреватель занимает нижнюю часть толщины z <= heater_z_max;
// при through_heater = true проходит сквозь всю толщину (для 2D-верификации).
// Параметры:
//   cfg     — параметры геометрии пластины;
//   x, y, z — физические координаты узла (мм).
// Возвращает:
//   true, если узел принадлежит области нагревателя с фиксированной температурой.
// ============================================================================
bool IsInsideHeater3D(const Plate3DConfig& cfg, double x, double y, double z) {
    double half = 0.5 * cfg.rect_size;
    bool in_xy = (std::abs(x - cfg.rect_cx) <= half) && (std::abs(y - cfg.rect_cy) <= half);
    if (!in_xy) return false;
    if (cfg.through_heater) return true;
    return z <= cfg.heater_z_max + 1e-9;
}

// ============================================================================
// IsInsideCornerArcCutout
// Проверяет, попадает ли точка (x, y) в отсечённый дугой правый верхний угол.
// Параметры:
//   cfg  — параметры геометрии пластины;
//   x, y — физические координаты (мм).
// Возвращает:
//   true, если точка лежит за пределами дуги выреза.
// ============================================================================
bool IsInsideCornerArcCutout(const Plate3DConfig& cfg, double x, double y) {
    double ax = cfg.width - cfg.arc_radius;
    double ay = cfg.height - cfg.arc_radius;
    if (x >= ax && y >= ay) {
        double dx = (x - ax) / cfg.arc_radius;
        double dy = (y - ay) / cfg.arc_radius;
        return (dx * dx + dy * dy) >= 1.0;
    }
    return false;
}

// ============================================================================
// BuildGrid3D
// Формирует плоскую 3D-сетку (SoA): выделяет непрерывные массивы маски узлов
// и начальных температур, расставляет ГУ I/II/III рода и выделяет «быстрые»
// внутренние узлы (CELL_INNER_FAST) для расчёта без условных ветвлений.
// Параметры:
//   cfg — конфигурация задачи.
// Возвращает:
//   Инициализированную структуру Grid3D.
// ============================================================================
Grid3D BuildGrid3D(const Plate3DConfig& cfg) {
    Grid3D g;
    g.h  = cfg.h;
    g.nx = static_cast<int>(std::floor(cfg.width  / cfg.h + 1e-9)) + 1;
    g.ny = static_cast<int>(std::floor(cfg.height / cfg.h + 1e-9)) + 1;
    g.nz = std::max(3, static_cast<int>(std::floor(cfg.depth / cfg.h + 1e-9)) + 1);

    size_t total = g.total_cells();
    g.mask.assign(total, CELL_OUTSIDE);
    g.T_init.assign(total, static_cast<float>(cfg.t_init));

    const uint8_t z_bc_cell  = (cfg.z_faces_bc == 2) ? CELL_BC2 : CELL_BC3;
    const uint8_t xy_bc_cell = (cfg.outer_xy_bc == 2) ? CELL_BC2 : CELL_BC3;

    // Шаг 1: классификация каждого узла по 3D-геометрии и граничным условиям
    for (int iz = 0; iz < g.nz; ++iz) {
        double z = iz * cfg.h;
        bool is_z_face = (iz == 0 || iz == g.nz - 1);
        for (int iy = 0; iy < g.ny; ++iy) {
            double y = iy * cfg.h;
            bool is_y_face = (iy == 0 || iy == g.ny - 1);
            for (int ix = 0; ix < g.nx; ++ix) {
                double x = ix * cfg.h;
                bool is_x_face = (ix == 0 || ix == g.nx - 1);
                size_t p = g.idx(ix, iy, iz);

                if (IsInsideHeater3D(cfg, x, y, z)) {
                    g.mask[p]   = CELL_BC1;
                    g.T_init[p] = static_cast<float>(cfg.t_hot);
                } else if (IsInsideCornerArcCutout(cfg, x, y)) {
                    g.mask[p] = xy_bc_cell;
                } else if (is_x_face || is_y_face) {
                    g.mask[p] = xy_bc_cell;
                } else if (is_z_face) {
                    g.mask[p] = z_bc_cell;
                } else {
                    g.mask[p] = CELL_INNER_BND;
                }
            }
        }
    }

    // Шаг 2: выделяем «быстрые» внутренние узлы (все 6 соседей — внутренние или ГУ I)
    g.active_inner = 0;
    g.fast_inner   = 0;
    for (int iz = 1; iz < g.nz - 1; ++iz) {
        for (int iy = 1; iy < g.ny - 1; ++iy) {
            for (int ix = 1; ix < g.nx - 1; ++ix) {
                size_t p = g.idx(ix, iy, iz);
                if (g.mask[p] != CELL_INNER_BND) continue;
                g.active_inner++;

                auto is_direct = [](uint8_t m) {
                    return m == CELL_INNER_BND || m == CELL_INNER_FAST || m == CELL_BC1;
                };
                bool all_direct =
                    is_direct(g.mask[g.idx(ix - 1, iy, iz)]) &&
                    is_direct(g.mask[g.idx(ix + 1, iy, iz)]) &&
                    is_direct(g.mask[g.idx(ix, iy - 1, iz)]) &&
                    is_direct(g.mask[g.idx(ix, iy + 1, iz)]) &&
                    is_direct(g.mask[g.idx(ix, iy, iz - 1)]) &&
                    is_direct(g.mask[g.idx(ix, iy, iz + 1)]);

                if (all_direct) {
                    g.mask[p] = CELL_INNER_FAST;
                    g.fast_inner++;
                }
            }
        }
    }

    // Шаг 3: индексы трёх датчиков по вертикали (нижний, срединный, верхний слои)
    g.probe_ix     = std::clamp(static_cast<int>(std::llround(cfg.probe_x / cfg.h)), 1, g.nx - 2);
    g.probe_iy     = std::clamp(static_cast<int>(std::llround(cfg.probe_y / cfg.h)), 1, g.ny - 2);
    g.probe_iz_bot = 1;
    g.probe_iz_mid = g.nz / 2;
    g.probe_iz_top = std::max(1, g.nz - 2);

    return g;
}

// ============================================================================
// ComputeCflSubsteps
// Вычисляет устойчивый подшаг по времени по 3D-критерию КФЛ: dt <= h^2 / (6*alpha).
// Гарантирует чётное число подшагов n_sub, чтобы после каждой секунды результат
// всегда возвращался в основной буфер d_curr (важно для CUDA Graph).
// Параметры:
//   cfg    — конфигурация задачи;
//   n_sub  — [выход] чётное число подшагов на 1 с;
//   dt_sub — [выход] фактический подшаг по времени (с).
// ============================================================================
void ComputeCflSubsteps(const Plate3DConfig& cfg, int& n_sub, double& dt_sub) {
    double dt_max  = (cfg.h * cfg.h) / (6.0 * cfg.alpha);
    double dt_safe = 0.9 * dt_max;
    n_sub = std::max(2, static_cast<int>(std::ceil(cfg.dt_out / dt_safe)));
    if (n_sub % 2 != 0) n_sub++;
    dt_sub = cfg.dt_out / static_cast<double>(n_sub);
}

// ============================================================================
// ResolveOutputStrides
// Автоматически подбирает пространственное и временное прореживание срезов
// пропорционально размерности пластины (<=160 узлов по большей стороне, ~25 кадров).
// Параметры:
//   cfg            — конфигурация;
//   grid           — построенная 3D-сетка;
//   spatial_stride — [выход] шаг прореживания по X/Y (>= 1);
//   time_stride    — [выход] интервал сохранения кадров, с (>= 1).
// ============================================================================
void ResolveOutputStrides(const Plate3DConfig& cfg, const Grid3D& grid,
                          int& spatial_stride, int& time_stride) {
    if (cfg.spatial_stride > 0) {
        spatial_stride = cfg.spatial_stride;
    } else {
        int max_dim = std::max(grid.nx, grid.ny);
        spatial_stride = std::max(1, static_cast<int>(std::ceil(max_dim / 160.0)));
    }

    if (cfg.time_stride > 0) {
        time_stride = cfg.time_stride;
    } else {
        int total_steps = std::max(1, static_cast<int>(std::llround(cfg.t_stop / cfg.dt_out)));
        time_stride = std::max(1, static_cast<int>(std::ceil(total_steps / 25.0)));
    }
}

// ============================================================================
// PrintProgressBar
// Отображает компактный однострочный прогресс-бар в консоли (обновляется через \r)
// с долей выполнения, текущим модельным временем, температурой в контрольной точке
// и оценкой оставшегося времени (ETA).
// Параметры:
//   label       — имя текущего решателя (например, "omp_16t" или "cuda_v3_graph");
//   step        — текущий шаг;
//   total_steps — общее число шагов;
//   cur_t       — текущее время симуляции (с);
//   cur_temp    — температура в центральной контрольной точке (°C);
//   elapsed_ms  — накопленное чистое время вычислений (мс).
// ============================================================================
void PrintProgressBar(const std::string& label, int step, int total_steps,
                      double cur_t, float cur_temp, double elapsed_ms) {
    const int bar_width = 24;
    double frac = (total_steps > 0) ? static_cast<double>(step) / total_steps : 1.0;
    int filled = static_cast<int>(std::round(frac * bar_width));

    double eta_ms = (step > 0 && step < total_steps)
                        ? (elapsed_ms / step) * (total_steps - step)
                        : 0.0;

    std::cout << "\r[" << std::left << std::setw(17) << label << "] [";
    for (int i = 0; i < bar_width; ++i) {
        std::cout << (i < filled ? '#' : '-');
    }
    std::cout << "] " << std::right << std::setw(3) << static_cast<int>(frac * 100.0) << "% | "
              << "t=" << std::setw(2) << static_cast<int>(cur_t) << "/" << total_steps << " с | "
              << "T=" << std::fixed << std::setprecision(1) << std::setw(5) << cur_temp << " °C | "
              << "ETA " << std::setprecision(2) << (eta_ms / 1000.0) << " с   "
              << std::flush;
    if (step >= total_steps) {
        std::cout << "\n";
    }
}

// ============================================================================
// SampleProbes
// Снимает показания трёх датчиков по толщине пластины (низ, центр, верх) и
// вычисляет среднюю и максимальную температуру во внутренних узлах.
// Параметры:
//   grid — структура 3D-сетки;
//   T    — текущее 3D-поле температур;
//   t    — текущее время симуляции (с).
// Возвращает:
//   Заполненную структуру ProbeRecord.
// ============================================================================
ProbeRecord SampleProbes(const Grid3D& grid, const std::vector<float>& T, double t) {
    ProbeRecord rec;
    rec.t        = t;
    rec.t_bottom = T[grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_bot)];
    rec.t_center = T[grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_mid)];
    rec.t_top    = T[grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_top)];

    double sum = 0.0;
    float tmax = -1e30f;
    int count  = 0;
    const size_t n = grid.total_cells();
    for (size_t i = 0; i < n; ++i) {
        uint8_t m = grid.mask[i];
        if (m == CELL_INNER_FAST || m == CELL_INNER_BND) {
            float v = T[i];
            sum += v;
            if (v > tmax) tmax = v;
            count++;
        }
    }
    rec.t_mean = (count > 0) ? static_cast<float>(sum / count) : 0.0f;
    rec.t_max  = (count > 0) ? tmax : 0.0f;
    return rec;
}

// ============================================================================
// ExtractOrthogonalSlices
// Извлекает три ортогональных 2D-среза из 3D-поля температур:
//   - XY при z = probe_iz_mid (середина толщины);
//   - XZ при y = probe_iy (через контрольную точку);
//   - YZ при x = probe_ix (через контрольную точку и заглублённый нагреватель).
// Параметры:
//   grid   — структура 3D-сетки;
//   T      — текущее 3D-поле температур;
//   stride — шаг пространственного прореживания по X и Y;
//   xy_out, xz_out, yz_out — [выход] буферы срезов в формате float32.
// ============================================================================
void ExtractOrthogonalSlices(const Grid3D& grid, const std::vector<float>& T, int stride,
                             std::vector<float>& xy_out,
                             std::vector<float>& xz_out,
                             std::vector<float>& yz_out) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    auto cell_val = [&](int ix, int iy, int iz) -> float {
        size_t p = grid.idx(ix, iy, iz);
        uint8_t m = grid.mask[p];
        if (m == CELL_INNER_FAST || m == CELL_INNER_BND || m == CELL_BC1) {
            return T[p];
        }
        return nan_val;
    };

    xy_out.clear();
    for (int iy = 0; iy < grid.ny; iy += stride) {
        for (int ix = 0; ix < grid.nx; ix += stride) {
            xy_out.push_back(cell_val(ix, iy, grid.probe_iz_top));
        }
    }

    xz_out.clear();
    for (int iz = 0; iz < grid.nz; ++iz) {
        for (int ix = 0; ix < grid.nx; ix += stride) {
            xz_out.push_back(cell_val(ix, grid.probe_iy, iz));
        }
    }

    yz_out.clear();
    for (int iz = 0; iz < grid.nz; ++iz) {
        for (int iy = 0; iy < grid.ny; iy += stride) {
            yz_out.push_back(cell_val(grid.probe_ix, iy, iz));
        }
    }
}

// ============================================================================
// EnsureDirectory
// Создаёт целевую директорию, если она не существует.
// Параметры:
//   path — путь к директории.
// Возвращает:
//   true при успехе, false при ошибке файловой системы.
// ============================================================================
bool EnsureDirectory(const std::string& path) {
    std::error_code ec;
    if (fs::exists(path, ec)) return true;
    return fs::create_directories(path, ec);
}

// ============================================================================
// SaveProbesTxt
// Записывает компактный текстовый файл probes.txt с историей температур
// по трём уровням толщины (низ, центр, верх), средней и максимальной.
// Параметры:
//   filepath — путь к выходному файлу;
//   probes   — вектор записей по шагам времени.
// ============================================================================
void SaveProbesTxt(const std::string& filepath, const std::vector<ProbeRecord>& probes) {
    std::ofstream out(filepath);
    out << "t_sec\tT_bottom_C\tT_center_C\tT_top_C\tT_mean_C\tT_max_C\n";
    out << std::fixed << std::setprecision(4);
    for (const auto& r : probes) {
        out << r.t << '\t' << r.t_bottom << '\t' << r.t_center << '\t'
            << r.t_top << '\t' << r.t_mean << '\t' << r.t_max << '\n';
    }
}

// ============================================================================
// SaveSliceMetaTxt
// Записывает метаданные пластины, сетки и параметров прореживания в slice_meta.txt.
// Параметры:
//   filepath       — путь к файлу метаданных;
//   cfg, grid      — конфигурация и параметры сетки;
//   spatial_stride — шаг прореживания по X/Y;
//   time_stride    — интервал между кадрами (с);
//   n_frames       — общее число сохранённых кадров.
// ============================================================================
void SaveSliceMetaTxt(const std::string& filepath, const Plate3DConfig& cfg,
                      const Grid3D& grid, int spatial_stride, int time_stride, int n_frames) {
    int snx = (grid.nx + spatial_stride - 1) / spatial_stride;
    int sny = (grid.ny + spatial_stride - 1) / spatial_stride;
    int snz = grid.nz;

    std::ofstream out(filepath);
    out << "width=" << cfg.width << "\n"
        << "height=" << cfg.height << "\n"
        << "depth=" << cfg.depth << "\n"
        << "heater_z_max=" << (cfg.through_heater ? cfg.depth : cfg.heater_z_max) << "\n"
        << "beta=" << cfg.beta << "\n"
        << "t_hot=" << cfg.t_hot << "\n"
        << "h=" << cfg.h << "\n"
        << "nx=" << grid.nx << "\n"
        << "ny=" << grid.ny << "\n"
        << "nz=" << grid.nz << "\n"
        << "snx=" << snx << "\n"
        << "sny=" << sny << "\n"
        << "snz=" << snz << "\n"
        << "spatial_stride=" << spatial_stride << "\n"
        << "time_stride=" << time_stride << "\n"
        << "n_frames=" << n_frames << "\n"
        << "probe_x=" << cfg.probe_x << "\n"
        << "probe_y=" << cfg.probe_y << "\n"
        << "probe_z_bot=" << (grid.probe_iz_bot * cfg.h) << "\n"
        << "probe_z_mid=" << (grid.probe_iz_mid * cfg.h) << "\n"
        << "probe_z_top=" << (grid.probe_iz_top * cfg.h) << "\n"
        << "z_faces_bc=" << cfg.z_faces_bc << "\n";
}

// ============================================================================
// SaveFinalSliceXYTxt
// Записывает один прореженный читаемый текстовый снимок финального поля XY.
// Параметры:
//   filepath — путь к файлу .txt;
//   grid     — структура 3D-сетки;
//   T        — финальное 3D-поле температур;
//   stride   — шаг прореживания по X/Y.
// ============================================================================
void SaveFinalSliceXYTxt(const std::string& filepath, const Grid3D& grid,
                         const std::vector<float>& T, int stride) {
    std::ofstream out(filepath);
    out << "# Final XY slice (top surface) at z = " << (grid.probe_iz_top * grid.h)
        << " mm (stride = " << stride << ")\n";
    out << "x_mm\ty_mm\tT_C\n";
    out << std::fixed << std::setprecision(3);
    for (int iy = 0; iy < grid.ny; iy += stride) {
        double y = iy * grid.h;
        for (int ix = 0; ix < grid.nx; ix += stride) {
            size_t p = grid.idx(ix, iy, grid.probe_iz_top);
            uint8_t m = grid.mask[p];
            if (m == CELL_INNER_FAST || m == CELL_INNER_BND || m == CELL_BC1) {
                out << (ix * grid.h) << '\t' << y << '\t' << T[p] << '\n';
            }
        }
    }
}

// ============================================================================
// AppendBenchmarkTxt
// Дописывает строку замера производительности в общий файл benchmarks.txt.
// Параметры:
//   filepath — путь к файлу бенчмарков;
//   cfg      — конфигурация запуска;
//   grid     — параметры сетки;
//   m        — собранные метрики решателя.
// ============================================================================
void AppendBenchmarkTxt(const std::string& filepath, const Plate3DConfig& cfg,
                        const Grid3D& grid, const SolverMetrics& m) {
    bool write_header = !fs::exists(filepath) || fs::file_size(filepath) == 0;
    std::ofstream out(filepath, std::ios::app);
    if (write_header) {
        out << "backend\tpreset\th_mm\tnx\tny\tnz\tactive_nodes\tt_stop_s\tn_sub\t"
               "threads\telapsed_ms\tt40_s\tmax_err_C\n";
    }
    out << std::fixed << std::setprecision(4)
        << m.backend << '\t' << cfg.preset << '\t' << cfg.h << '\t'
        << grid.nx << '\t' << grid.ny << '\t' << grid.nz << '\t'
        << grid.active_inner << '\t' << cfg.t_stop << '\t' << m.n_sub << '\t'
        << cfg.num_threads << '\t' << m.elapsed_ms << '\t'
        << m.t40_sec << '\t' << m.max_abs_err << '\n';
}

// ============================================================================
// ComputeMaxAbsError
// Вычисляет максимальную абсолютную разницу температур (°C) между двумя
// 3D-полями на всех активных внутренних узлах сетки.
// Параметры:
//   grid — структура 3D-сетки;
//   ref  — эталонное поле температур;
//   test — проверяемое поле температур.
// Возвращает:
//   Максимальную абсолютную ошибку (°C).
// ============================================================================
double ComputeMaxAbsError(const Grid3D& grid, const std::vector<float>& ref,
                          const std::vector<float>& test) {
    double max_err = 0.0;
    const size_t n = grid.total_cells();
    for (size_t i = 0; i < n; ++i) {
        uint8_t m = grid.mask[i];
        if (m == CELL_INNER_FAST || m == CELL_INNER_BND) {
            double e = std::abs(static_cast<double>(ref[i]) - static_cast<double>(test[i]));
            if (e > max_err) max_err = e;
        }
    }
    return max_err;
}

// ============================================================================
// EvalNeighborTemp
// Возвращает эффективную температуру соседа для приграничного узла с учётом
// типа граничного условия (I, II или III рода).
// Параметры:
//   T_curr        — текущее 3D-поле температур;
//   mask          — маска типов узлов;
//   nb_idx        — линейный индекс соседа;
//   t_self        — температура центрального узла;
//   inv_1_plus_bh — предвычисленный множитель 1 / (1 + beta * h).
// Возвращает:
//   Температуру соседнего узла для 7-точечного шаблона.
// ============================================================================
static inline float EvalNeighborTemp(const float* T_curr, const uint8_t* mask,
                                     size_t nb_idx, float t_self, float inv_1_plus_bh) {
    uint8_t m = mask[nb_idx];
    if (m == CELL_INNER_FAST || m == CELL_INNER_BND || m == CELL_BC1) {
        return T_curr[nb_idx];
    }
    if (m == CELL_BC2) {
        return t_self;
    }
    if (m == CELL_BC3) {
        return t_self * inv_1_plus_bh;
    }
    return t_self;
}

// ============================================================================
// SolveExplicitCPU
// Выполняет явное 3D-моделирование на CPU (1 поток или OpenMP, вплоть до 16+
// потоков). Использует линеаризованный внешний цикл по (iz, iy) — это полностью
// совместимо с OpenMP 2.0 (MSVC /openmp без предупреждений) и равномерно
// нагружает все логические потоки даже на тонких по Z сетках.
// Параметры:
//   cfg          — конфигурация моделирования;
//   grid         — построенная 3D-сетка;
//   T_final      — [выход] финальное 3D-поле температур;
//   write_slices — сохранять ли бинарные срезы и probes.txt.
// Возвращает:
//   Структуру SolverMetrics со временем расчёта, временем t40 и историей датчиков.
// ============================================================================
SolverMetrics SolveExplicitCPU(const Plate3DConfig& cfg, const Grid3D& grid,
                               std::vector<float>& T_final, bool write_slices) {
    SolverMetrics metrics;
    metrics.backend = (cfg.num_threads <= 1)
                          ? "cpu_1t"
                          : ("omp_" + std::to_string(cfg.num_threads) + "t");

    ComputeCflSubsteps(cfg, metrics.n_sub, metrics.dt_sub);
    const float r = static_cast<float>(cfg.alpha * metrics.dt_sub / (cfg.h * cfg.h));
    const float c_center = 1.0f - 6.0f * r;
    const float inv_1_plus_bh = static_cast<float>(1.0 / (1.0 + cfg.beta * cfg.h));

    std::vector<float> T_curr = grid.T_init;
    std::vector<float> T_next = grid.T_init;

    const int nx = grid.nx;
    const int ny = grid.ny;
    const int nz = grid.nz;
    const int ny_inner = ny - 2;
    const int total_rows = (nz - 2) * ny_inner;
    const size_t stride_y = static_cast<size_t>(nx);
    const size_t stride_z = static_cast<size_t>(nx) * ny;
    const uint8_t* mask_ptr = grid.mask.data();

    int spatial_stride = 1, time_stride = 1;
    ResolveOutputStrides(cfg, grid, spatial_stride, time_stride);

    std::ofstream f_xy, f_xz, f_yz;
    std::vector<float> buf_xy, buf_xz, buf_yz;
    int saved_frames = 0;

    if (write_slices) {
        EnsureDirectory(cfg.outdir);
        f_xy.open(cfg.outdir + "/slice_xy.bin", std::ios::binary);
        f_xz.open(cfg.outdir + "/slice_xz.bin", std::ios::binary);
        f_yz.open(cfg.outdir + "/slice_yz.bin", std::ios::binary);
    }

    omp_set_num_threads(cfg.num_threads);
    const int total_steps = static_cast<int>(std::llround(cfg.t_stop / cfg.dt_out));
    double compute_ms = 0.0;

    metrics.probes.push_back(SampleProbes(grid, T_curr, 0.0));
    if (write_slices) {
        ExtractOrthogonalSlices(grid, T_curr, spatial_stride, buf_xy, buf_xz, buf_yz);
        f_xy.write(reinterpret_cast<const char*>(buf_xy.data()), buf_xy.size() * sizeof(float));
        f_xz.write(reinterpret_cast<const char*>(buf_xz.data()), buf_xz.size() * sizeof(float));
        f_yz.write(reinterpret_cast<const char*>(buf_yz.data()), buf_yz.size() * sizeof(float));
        saved_frames++;
    }

    for (int step = 1; step <= total_steps; ++step) {
        auto t0 = std::chrono::high_resolution_clock::now();

        for (int sub = 0; sub < metrics.n_sub; ++sub) {
            const float* src = T_curr.data();
            float* dst = T_next.data();

            // Линеаризованный цикл (iz, iy) — полная загрузка 16 потоков и 0 предупреждений MSVC
            #pragma omp parallel for schedule(static) if(cfg.num_threads > 1)
            for (int zy = 0; zy < total_rows; ++zy) {
                int iz = 1 + zy / ny_inner;
                int iy = 1 + zy % ny_inner;
                size_t row = static_cast<size_t>(iz) * stride_z + static_cast<size_t>(iy) * stride_y;
                for (int ix = 1; ix < nx - 1; ++ix) {
                    size_t p = row + ix;
                    uint8_t m = mask_ptr[p];
                    if (m == CELL_INNER_FAST) {
                        dst[p] = c_center * src[p] + r * (
                            src[p - 1] + src[p + 1] +
                            src[p - stride_y] + src[p + stride_y] +
                            src[p - stride_z] + src[p + stride_z]);
                    } else if (m == CELL_INNER_BND) {
                        float tc = src[p];
                        float sum_nb =
                            EvalNeighborTemp(src, mask_ptr, p - 1, tc, inv_1_plus_bh) +
                            EvalNeighborTemp(src, mask_ptr, p + 1, tc, inv_1_plus_bh) +
                            EvalNeighborTemp(src, mask_ptr, p - stride_y, tc, inv_1_plus_bh) +
                            EvalNeighborTemp(src, mask_ptr, p + stride_y, tc, inv_1_plus_bh) +
                            EvalNeighborTemp(src, mask_ptr, p - stride_z, tc, inv_1_plus_bh) +
                            EvalNeighborTemp(src, mask_ptr, p + stride_z, tc, inv_1_plus_bh);
                        dst[p] = c_center * tc + r * sum_nb;
                    }
                }
            }
            std::swap(T_curr, T_next);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        double cur_t = step * cfg.dt_out;
        ProbeRecord rec = SampleProbes(grid, T_curr, cur_t);
        metrics.probes.push_back(rec);

        if (metrics.t40_sec < 0.0 && rec.t_top >= cfg.target_temp) {
            metrics.t40_sec = cur_t;
        }

        if (cfg.show_progress) {
            PrintProgressBar(metrics.backend, step, total_steps, cur_t, rec.t_top, compute_ms);
        }

        if (write_slices && (step % time_stride == 0 || step == total_steps)) {
            ExtractOrthogonalSlices(grid, T_curr, spatial_stride, buf_xy, buf_xz, buf_yz);
            f_xy.write(reinterpret_cast<const char*>(buf_xy.data()), buf_xy.size() * sizeof(float));
            f_xz.write(reinterpret_cast<const char*>(buf_xz.data()), buf_xz.size() * sizeof(float));
            f_yz.write(reinterpret_cast<const char*>(buf_yz.data()), buf_yz.size() * sizeof(float));
            saved_frames++;
        }
    }

    metrics.elapsed_ms = compute_ms;
    T_final = std::move(T_curr);

    if (write_slices) {
        f_xy.close();
        f_xz.close();
        f_yz.close();
        SaveProbesTxt(cfg.outdir + "/probes.txt", metrics.probes);
        SaveSliceMetaTxt(cfg.outdir + "/slice_meta.txt", cfg, grid,
                         spatial_stride, time_stride, saved_frames);
        if (cfg.dump_txt_xy) {
            SaveFinalSliceXYTxt(cfg.outdir + "/final_slice_xy.txt", grid, T_final, spatial_stride);
        }
    }

    return metrics;
}

#ifndef HEAT3D_NO_MAIN
// ============================================================================
// main
// Точка входа CPU-версии программы. Выполняет эталонный однопоточный прогон
// и многопоточный прогон OpenMP (по умолчанию до 16 потоков), сверяет точность
// и сохраняет оптимизированные срезы и текстовые отчёты.
// Параметры:
//   argc, argv — флаги командной строки (см. --help).
// Возвращает:
//   0 при успешном завершении.
// ============================================================================
int main(int argc, char* argv[]) {
    Plate3DConfig cfg;
    if (!ParseCliArgs(argc, argv, cfg)) return 0;

    Grid3D grid = BuildGrid3D(cfg);
    int spatial_stride = 1, time_stride = 1;
    ResolveOutputStrides(cfg, grid, spatial_stride, time_stride);

    std::cout << "=== 3D Моделирование теплопроводности (CPU / OpenMP) ===\n"
              << "Пресет: " << cfg.preset
              << " | Пластина: " << cfg.width << " x " << cfg.height << " x " << cfg.depth << " мм\n"
              << "Нагреватель: " << (cfg.through_heater ? "сквозной (2D-режим)"
                                                        : (cfg.heater_z_max <= 1e-9 ? std::string("нижняя грань (z=0)") : ("заглублённый 0.." + std::to_string(static_cast<int>(cfg.heater_z_max)) + " мм")))
              << " | beta = " << cfg.beta << " 1/мм | ГУ по Z: " << cfg.z_faces_bc << "\n"
              << "Сетка: " << grid.nx << " x " << grid.ny << " x " << grid.nz
              << " (активных узлов: " << grid.active_inner << ")\n\n";

    Plate3DConfig cfg_1t = cfg;
    cfg_1t.num_threads = 1;
    std::vector<float> T_ref;
    SolverMetrics m_1t = SolveExplicitCPU(cfg_1t, grid, T_ref, cfg.save_output && cfg.num_threads == 1);

    std::cout << "[" << m_1t.backend << "] Время: " << std::fixed << std::setprecision(2)
              << m_1t.elapsed_ms << " мс | t(40°C)="
              << (m_1t.t40_sec >= 0 ? std::to_string(static_cast<int>(m_1t.t40_sec)) + " с" : "не достигнута")
              << " | T(низ/центр/верх)=" << m_1t.probes.back().t_bottom << " / "
              << m_1t.probes.back().t_center << " / " << m_1t.probes.back().t_top << " °C\n";

    if (cfg.save_output) {
        EnsureDirectory(cfg.outdir);
        AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg_1t, grid, m_1t);
    }

    if (cfg.num_threads > 1) {
        std::vector<float> T_omp;
        SolverMetrics m_omp = SolveExplicitCPU(cfg, grid, T_omp, cfg.save_output);
        m_omp.max_abs_err = ComputeMaxAbsError(grid, T_ref, T_omp);
        double speedup = m_1t.elapsed_ms / std::max(1e-6, m_omp.elapsed_ms);

        std::cout << "[" << m_omp.backend << "] Время: " << std::fixed << std::setprecision(2)
                  << m_omp.elapsed_ms << " мс | Ускорение vs 1t: " << speedup << "x"
                  << " | Ошибка: " << std::setprecision(6) << m_omp.max_abs_err << " °C\n";

        if (cfg.save_output) {
            AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg, grid, m_omp);
        }
    }

    if (cfg.save_output) {
        std::cout << "\nРезультаты сохранены в папку: " << cfg.outdir << "\n";
    }
    return 0;
}
#endif