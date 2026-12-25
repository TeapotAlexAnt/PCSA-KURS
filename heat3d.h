#ifndef HEAT3D_H
#define HEAT3D_H

#include <cstdint>
#include <string>
#include <vector>

// ============================================================================
// Типы узлов 3D-сетки (компактная 1-байтовая маска для SoA-представления)
// ============================================================================
enum CellType : uint8_t {
    CELL_OUTSIDE    = 0, // Узел вне расчётной области
    CELL_INNER_BND  = 1, // Внутренний узел, имеющий хотя бы одного соседа с ГУ II/III рода
    CELL_BC1        = 2, // Граничный/источниковый узел с ГУ I рода (постоянная температура T_hot)
    CELL_BC2        = 3, // Граничный узел с ГУ II рода (теплоизоляция, dT/dn = 0)
    CELL_BC3        = 4, // Граничный узел с ГУ III рода (конвективный теплообмен)
    CELL_INNER_FAST = 5  // Внутренний узел, все 6 соседей которого — внутренние или ГУ I рода
};

// ============================================================================
// Конфигурация геометрии 3D-пластины, физических параметров и режимов расчёта
// ============================================================================
struct Plate3DConfig {
    // Габариты 3D-пластины (мм)
    double width  = 500.0; // Размер по X (мм)
    double height = 400.0; // Размер по Y (мм)
    double depth  = 60.0;  // Толщина пластины по Z (мм)

    // Параметры встроенного нагревателя (ГУ I рода, T = T_hot):
    // По умолчанию нагреватель заглублён в нижнюю половину толщины z in [0, heater_z_max],
    // а над ним находится сплошной металл — это создаёт выраженный 3D-поток тепла по оси Z.
    double rect_cx      = 155.0; // X центра нагревателя (мм)
    double rect_cy      = 255.0; // Y центра нагревателя (мм)
    double rect_size    = 150.0; // Сторона квадратного нагревателя в плане XY (мм)
    double heater_z_max = 0.0;  // Высота заглубления нагревателя по Z (мм); если >= depth — сквозной
    bool through_heater = false; // true — сквозной вырез по Z (режим 2D-верификации с ЛР 1–2)

    // Параметры скруглённого углового выреза в правом верхнем углу (ГУ III рода)
    double arc_radius = 150.0; // Радиус дуги выреза (мм)

    // Координаты контрольной вертикали (датчики на трёх уровнях по Z)
    double probe_x     = 150.0; // X контрольной точки (мм)
    double probe_y     = 150.0; // Y контрольной точки (мм)
    double target_temp = 40.0;  // Целевая температура достижения (°C)

    // Физические параметры задачи
    double alpha  = 200.0; // Коэффициент температуропроводности (мм^2/с)
    double t_init = 0.0;   // Начальная температура пластины (°C)
    double t_hot  = 160.0; // Температура нагревателя, ГУ I рода (°C)
    double beta   = 0.002; // Приведённый коэффициент теплоотдачи alpha_conv/lambda (1/мм)

    // Граничные условия по граням: 2 — Неймана (адиабата), 3 — Робина (конвекция)
    int outer_xy_bc = 3; // Внешние боковые грани X/Y и дуга
    int z_faces_bc  = 3; // Верхняя и нижняя грани Z=0 и Z=depth

    // Параметры сетки и времени
    double h      = 10.0; // Шаг пространственной сетки (мм)
    double dt_out = 1.0;  // Внешний шаг снятия показаний и прогресса (с)
    double t_stop = 40.0; // Время моделирования (с)

    // Параметры параллелизации, вывода и отладки
    int num_threads    = 16;    // Число потоков OpenMP (по умолчанию 16 для Ryzen 7 9800X3D)
    bool save_output   = true;  // Сохранять probes.txt, бинарные срезы и срез .txt
    bool dump_txt_xy   = true;  // Сохранить финальный XY-срез в читаемый .txt
    bool show_progress = true;  // Отображать консольный прогресс-бар
    int spatial_stride = 0;     // Шаг прореживания срезов (0 — автоподбор по размерности)
    int time_stride    = 0;     // Интервал сохранения кадров в секундах (0 — автоподбор)
    std::string preset = "debug";
    std::string outdir = "results_3d";
};

// ============================================================================
// Плоское SoA-представление 3D-сетки (Structure of Arrays)
// ============================================================================
struct Grid3D {
    int nx = 0; // Число узлов по X
    int ny = 0; // Число узлов по Y
    int nz = 0; // Число узлов по Z
    double h = 10.0;

    int active_inner = 0; // Число активных внутренних узлов
    int fast_inner   = 0; // Число «быстрых» внутренних узлов (без ветвлений по ГУ)

    // Индексы трёх контрольных датчиков по толщине пластины в точке (probe_x, probe_y)
    int probe_ix = 0, probe_iy = 0;
    int probe_iz_bot = 1; // Нижний слой (ближе к заглублённому нагревателю)
    int probe_iz_mid = 1; // Середина толщины (Lz / 2)
    int probe_iz_top = 1; // Верхний слой (под верхней охлаждаемой гранью)

    std::vector<uint8_t> mask; // Маска типов узлов размером nx * ny * nz (1 байт/узел)
    std::vector<float> T_init; // Начальное поле температур размером nx * ny * nz (4 байта/узел)

    // Вычисляет линейный индекс узла (ix, iy, iz) в плоском массиве (X — самый быстрый индекс).
    inline size_t idx(int ix, int iy, int iz) const {
        return (static_cast<size_t>(iz) * ny + iy) * nx + ix;
    }

    // Возвращает общее число ячеек в плоском 3D-массиве.
    inline size_t total_cells() const {
        return static_cast<size_t>(nx) * ny * nz;
    }
};

// ============================================================================
// Запись истории температуры в контрольных точках для одного шага по времени
// ============================================================================
struct ProbeRecord {
    double t = 0.0;        // Время симуляции (с)
    float t_bottom = 0.0f; // Температура у нижней грани (z = h)
    float t_center = 0.0f; // Температура в центре толщины (z = Lz/2)
    float t_top    = 0.0f; // Температура у верхней грани (z = Lz - h)
    float t_mean   = 0.0f; // Средняя температура по всем внутренним узлам
    float t_max    = 0.0f; // Максимальная температура во внутренних узлах
};

// ============================================================================
// Итоговые метрики одного прогона решателя
// ============================================================================
struct SolverMetrics {
    std::string backend;      // Имя реализации (cpu_1t, omp_16t, cuda_v1_global, ...)
    double elapsed_ms = 0.0;  // Чистое время расчёта без учёта дискового I/O (мс)
    double t40_sec    = -1.0; // Время достижения 40°C в центральной точке (-1 если не достигнута)
    int n_sub         = 2;    // Чётное число подшагов по КФЛ на 1 секунду
    double dt_sub     = 0.5;  // Фактический подшаг по времени (с)
    double max_abs_err = 0.0; // Максимальная абсолютная ошибка относительно эталона (°C)
    std::vector<ProbeRecord> probes; // История показаний датчиков
};

// ============================================================================
// Прототипы функций (реализация в heat3d_cpu.cpp)
// ============================================================================

// Применяет именованный пресет параметров ("debug", "medium", "bench", "fine").
void ApplyPreset(Plate3DConfig& cfg, const std::string& preset_name);

// Разбирает аргументы командной строки и заполняет конфигурацию задачи.
bool ParseCliArgs(int argc, char* argv[], Plate3DConfig& cfg);

// Проверяет, попадает ли точка (x, y, z) в область встроенного нагревателя (ГУ I рода).
bool IsInsideHeater3D(const Plate3DConfig& cfg, double x, double y, double z);

// Проверяет, попадает ли точка (x, y) в скруглённый угловой вырез (ГУ III рода).
bool IsInsideCornerArcCutout(const Plate3DConfig& cfg, double x, double y);

// Строит плоскую 3D-сетку, расставляет маски ГУ и вычисляет индексы датчиков.
Grid3D BuildGrid3D(const Plate3DConfig& cfg);

// Вычисляет устойчивый подшаг по времени и чётное число подшагов по 3D-критерию КФЛ.
void ComputeCflSubsteps(const Plate3DConfig& cfg, int& n_sub, double& dt_sub);

// Подбирает оптимальные шаги пространственного и временного прореживания под размерность сетки.
void ResolveOutputStrides(const Plate3DConfig& cfg, const Grid3D& grid,
                          int& spatial_stride, int& time_stride);

// Выводит однострочный консольный прогресс-бар расчёта с текущим временем и температурой.
void PrintProgressBar(const std::string& label, int step, int total_steps,
                      double cur_t, float cur_temp, double elapsed_ms);

// Вычисляет показания трёх датчиков по толщине, среднюю и максимальную температуру.
ProbeRecord SampleProbes(const Grid3D& grid, const std::vector<float>& T, double t);

// Извлекает 3 ортогональных 2D-среза (XY, XZ, YZ) с прореживанием и NaN-маскированием.
void ExtractOrthogonalSlices(const Grid3D& grid, const std::vector<float>& T, int stride,
                             std::vector<float>& xy_out,
                             std::vector<float>& xz_out,
                             std::vector<float>& yz_out);

// Создаёт выходную директорию (если её ещё нет).
bool EnsureDirectory(const std::string& path);

// Сохраняет компактный текстовый файл probes.txt с историей температур датчиков.
void SaveProbesTxt(const std::string& filepath, const std::vector<ProbeRecord>& probes);

// Сохраняет файл метаданных slice_meta.txt для автоматической подстройки графиков Python.
void SaveSliceMetaTxt(const std::string& filepath, const Plate3DConfig& cfg,
                      const Grid3D& grid, int spatial_stride, int time_stride, int n_frames);

// Сохраняет прореженный текстовый снимок финального поля XY для ручной отладки.
void SaveFinalSliceXYTxt(const std::string& filepath, const Grid3D& grid,
                         const std::vector<float>& T, int stride);

// Дописывает строку замера производительности в общий файл benchmarks.txt.
void AppendBenchmarkTxt(const std::string& filepath, const Plate3DConfig& cfg,
                        const Grid3D& grid, const SolverMetrics& m);

// Вычисляет максимальную абсолютную разницу (°C) между двумя 3D-полями на активных узлах.
double ComputeMaxAbsError(const Grid3D& grid, const std::vector<float>& ref,
                          const std::vector<float>& test);

// Запускает явный 3D-решатель на CPU (1 поток или OpenMP) с плоскими массивами SoA.
SolverMetrics SolveExplicitCPU(const Plate3DConfig& cfg, const Grid3D& grid,
                               std::vector<float>& T_final, bool write_slices);

#endif // HEAT3D_H