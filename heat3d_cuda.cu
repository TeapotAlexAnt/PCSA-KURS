#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

// Подключаем общую логику сетки, CPU-эталона, прогресс-бара и I/O без функции main
#define HEAT3D_NO_MAIN
#include "heat3d_cpu.cpp"

// Размеры тайла для 2.5D Shared Memory ядра (ширина 32 = 1 полный варп по X)
constexpr int TILE_X = 32;
constexpr int TILE_Y = 8;

// Режимы выполнения на GPU
enum CudaMode {
    CUDA_V1_GLOBAL    = 1, // Базовое 3D-ядро на глобальной памяти (8x8x4)
    CUDA_V2_SHARED25D = 2, // 2.5D Shared Memory (32x8) + регистровый стриминг по Z
    CUDA_V3_GRAPH     = 3  // Коалесцированное 3D-ядро (32x4x2, __ldg) + CUDA Graph
};

// ============================================================================
// CheckCuda
// Проверяет код возврата вызова CUDA API и завершает программу при ошибке.
// Параметры:
//   err  — код ошибки cudaError_t;
//   expr — текстовое описание вызова;
//   line — номер строки.
// ============================================================================
static inline void CheckCuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "\nCUDA ошибка в строке " << line << " (" << expr << "): "
                  << cudaGetErrorString(err) << "\n";
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) CheckCuda((call), #call, __LINE__)

// ============================================================================
// EvalNeighborDevice
// Device-функция вычисления температуры соседа для приграничного узла на GPU
// с учётом ГУ I, II и III рода (использует read-only кэш __ldg).
// Параметры:
//   T_curr        — указатель на текущее 3D-поле температур;
//   mask          — указатель на маску типов узлов;
//   nb_idx        — линейный индекс соседнего узла;
//   t_self        — температура центрального узла;
//   inv_1_plus_bh — коэффициент 1 / (1 + beta * h).
// Возвращает:
//   Эффективную температуру соседнего узла.
// ============================================================================
__device__ __forceinline__ float EvalNeighborDevice(
    const float* __restrict__ T_curr,
    const uint8_t* __restrict__ mask,
    size_t nb_idx,
    float t_self,
    float inv_1_plus_bh)
{
    uint8_t m = __ldg(&mask[nb_idx]);
    if (m == CELL_INNER_FAST || m == CELL_INNER_BND || m == CELL_BC1) {
        return __ldg(&T_curr[nb_idx]);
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
// KernelHeat3D_Global (CUDA v1 и v3 — прямое 3D-ядро с __ldg-кэшированием)
// Выполняет один явный подшаг для 7-точечного 3D-шаблона. В режиме v3
// запускается с коалесцированной конфигурацией блока (32x4x2) внутри CUDA Graph.
// Параметры:
//   src, dst      — входной и выходной массивы температур в глобальной памяти;
//   mask          — маска типов узлов;
//   nx, ny, nz    — размерности 3D-сетки;
//   c_center, r   — коэффициенты явной разностной схемы;
//   inv_1_plus_bh — коэффициент для ГУ III рода.
// ============================================================================
__global__ void KernelHeat3D_Global(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int nx, int ny, int nz,
    float c_center, float r, float inv_1_plus_bh)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix <= 0 || ix >= nx - 1 || iy <= 0 || iy >= ny - 1 || iz <= 0 || iz >= nz - 1) {
        return;
    }

    size_t stride_y = static_cast<size_t>(nx);
    size_t stride_z = static_cast<size_t>(nx) * ny;
    size_t p = static_cast<size_t>(iz) * stride_z + static_cast<size_t>(iy) * stride_y + ix;

    uint8_t m = __ldg(&mask[p]);
    if (m == CELL_INNER_FAST) {
        dst[p] = c_center * __ldg(&src[p]) + r * (
            __ldg(&src[p - 1]) + __ldg(&src[p + 1]) +
            __ldg(&src[p - stride_y]) + __ldg(&src[p + stride_y]) +
            __ldg(&src[p - stride_z]) + __ldg(&src[p + stride_z]));
    } else if (m == CELL_INNER_BND) {
        float tc = __ldg(&src[p]);
        float sum_nb =
            EvalNeighborDevice(src, mask, p - 1, tc, inv_1_plus_bh) +
            EvalNeighborDevice(src, mask, p + 1, tc, inv_1_plus_bh) +
            EvalNeighborDevice(src, mask, p - stride_y, tc, inv_1_plus_bh) +
            EvalNeighborDevice(src, mask, p + stride_y, tc, inv_1_plus_bh) +
            EvalNeighborDevice(src, mask, p - stride_z, tc, inv_1_plus_bh) +
            EvalNeighborDevice(src, mask, p + stride_z, tc, inv_1_plus_bh);
        dst[p] = c_center * tc + r * sum_nb;
    }
}

// ============================================================================
// KernelHeat3D_Shared25D (CUDA v2 — 2.5D Shared Memory 32x8 + стриминг по Z)
// Кэширует слой XY в разделяемой памяти sh[TILE_Y+2][TILE_X+3] (ширина 32
// обеспечивает коалесцирование варпа, паддинг +1 исключает конфликты банков),
// а слои z-1, z, z+1 хранит в регистрах.
// Параметры:
//   src, dst      — входной и выходной массивы температур;
//   mask          — маска типов узлов;
//   nx, ny, nz    — размерности 3D-сетки;
//   c_center, r   — коэффициенты явной разностной схемы;
//   inv_1_plus_bh — коэффициент для ГУ III рода.
// ============================================================================
__global__ void KernelHeat3D_Shared25D(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint8_t* __restrict__ mask,
    int nx, int ny, int nz,
    float c_center, float r, float inv_1_plus_bh)
{
    __shared__ float sh[TILE_Y + 2][TILE_X + 3];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int ix = blockIdx.x * TILE_X + tx + 1;
    int iy = blockIdx.y * TILE_Y + ty + 1;

    size_t stride_y = static_cast<size_t>(nx);
    size_t stride_z = static_cast<size_t>(nx) * ny;
    bool in_xy = (ix < nx - 1) && (iy < ny - 1);

    float t_below = 0.0f;
    float t_curr  = 0.0f;
    float t_above = 0.0f;

    if (in_xy) {
        size_t p0 = static_cast<size_t>(iy) * stride_y + ix;
        t_below = __ldg(&src[p0]);
        t_curr  = __ldg(&src[p0 + stride_z]);
    }

    for (int iz = 1; iz < nz - 1; ++iz) {
        size_t p = static_cast<size_t>(iz) * stride_z + static_cast<size_t>(iy) * stride_y + ix;

        if (in_xy) {
            t_above = __ldg(&src[p + stride_z]);
            sh[ty + 1][tx + 1] = t_curr;

            if (tx == 0) {
                sh[ty + 1][0] = __ldg(&src[p - 1]);
            }
            if (tx == TILE_X - 1 || ix == nx - 2) {
                sh[ty + 1][tx + 2] = __ldg(&src[p + 1]);
            }
            if (ty == 0) {
                sh[0][tx + 1] = __ldg(&src[p - stride_y]);
            }
            if (ty == TILE_Y - 1 || iy == ny - 2) {
                sh[ty + 2][tx + 1] = __ldg(&src[p + stride_y]);
            }
        }
        __syncthreads();

        if (in_xy) {
            uint8_t m = __ldg(&mask[p]);
            if (m == CELL_INNER_FAST) {
                dst[p] = c_center * t_curr + r * (
                    sh[ty + 1][tx] + sh[ty + 1][tx + 2] +
                    sh[ty][tx + 1] + sh[ty + 2][tx + 1] +
                    t_below + t_above);
            } else if (m == CELL_INNER_BND) {
                float sum_nb =
                    EvalNeighborDevice(src, mask, p - 1, t_curr, inv_1_plus_bh) +
                    EvalNeighborDevice(src, mask, p + 1, t_curr, inv_1_plus_bh) +
                    EvalNeighborDevice(src, mask, p - stride_y, t_curr, inv_1_plus_bh) +
                    EvalNeighborDevice(src, mask, p + stride_y, t_curr, inv_1_plus_bh) +
                    EvalNeighborDevice(src, mask, p - stride_z, t_curr, inv_1_plus_bh) +
                    EvalNeighborDevice(src, mask, p + stride_z, t_curr, inv_1_plus_bh);
                dst[p] = c_center * t_curr + r * sum_nb;
            }
        }
        __syncthreads();

        t_below = t_curr;
        t_curr  = t_above;
    }
}

// ============================================================================
// SolveExplicitCUDA
// Запускает явное 3D-моделирование на GPU в одном из трёх режимов:
//   - CUDA_V1_GLOBAL    : базовое 3D-ядро (8x8x4);
//   - CUDA_V2_SHARED25D : 2.5D Shared Memory (32x8) + регистровый стриминг по Z;
//   - CUDA_V3_GRAPH     : коалесцированное 3D-ядро (32x4x2) + CUDA Graph.
// Параметры:
//   cfg          — конфигурация моделирования;
//   grid         — построенная 3D-сетка;
//   mode         — выбранный режим GPU-ядра;
//   T_final      — [выход] финальное 3D-поле температур на хосте;
//   write_slices — сохранять ли бинарные срезы и probes.txt.
// Возвращает:
//   Структуру SolverMetrics со временем работы GPU, t40 и историей датчиков.
// ============================================================================
SolverMetrics SolveExplicitCUDA(const Plate3DConfig& cfg, const Grid3D& grid,
                                CudaMode mode, std::vector<float>& T_final,
                                bool write_slices)
{
    SolverMetrics metrics;
    if (mode == CUDA_V1_GLOBAL)    metrics.backend = "cuda_v1_global";
    if (mode == CUDA_V2_SHARED25D) metrics.backend = "cuda_v2_shared25d";
    if (mode == CUDA_V3_GRAPH)     metrics.backend = "cuda_v3_graph";

    ComputeCflSubsteps(cfg, metrics.n_sub, metrics.dt_sub);
    const float r = static_cast<float>(cfg.alpha * metrics.dt_sub / (cfg.h * cfg.h));
    const float c_center = 1.0f - 6.0f * r;
    const float inv_1_plus_bh = static_cast<float>(1.0 / (1.0 + cfg.beta * cfg.h));

    const size_t total   = grid.total_cells();
    const size_t bytes_T = total * sizeof(float);
    const size_t bytes_M = total * sizeof(uint8_t);

    float* d_curr = nullptr;
    float* d_next = nullptr;
    uint8_t* d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_curr, bytes_T));
    CUDA_CHECK(cudaMalloc(&d_next, bytes_T));
    CUDA_CHECK(cudaMalloc(&d_mask, bytes_M));

    CUDA_CHECK(cudaMemcpy(d_curr, grid.T_init.data(), bytes_T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_next, grid.T_init.data(), bytes_T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, grid.mask.data(),   bytes_M, cudaMemcpyHostToDevice));

    float* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, bytes_T));

    cudaStream_t stream_compute, stream_copy;
    CUDA_CHECK(cudaStreamCreate(&stream_compute));
    CUDA_CHECK(cudaStreamCreate(&stream_copy));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // Конфигурации сетки блоков для каждого режима
    dim3 block_v1(8, 8, 4);
    dim3 grid_v1((grid.nx + block_v1.x - 1) / block_v1.x,
                 (grid.ny + block_v1.y - 1) / block_v1.y,
                 (grid.nz + block_v1.z - 1) / block_v1.z);

    dim3 block_v2(TILE_X, TILE_Y, 1);
    dim3 grid_v2((grid.nx - 2 + TILE_X - 1) / TILE_X,
                 (grid.ny - 2 + TILE_Y - 1) / TILE_Y,
                 1);

    dim3 block_v3(32, 4, 2);
    dim3 grid_v3((grid.nx + block_v3.x - 1) / block_v3.x,
                 (grid.ny + block_v3.y - 1) / block_v3.y,
                 (grid.nz + block_v3.z - 1) / block_v3.z);

    // Захват CUDA Graph для режима v3 (все n_sub подшагов одной секунды в одном графе)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (mode == CUDA_V3_GRAPH) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_compute, cudaStreamCaptureModeGlobal));
        for (int sub = 0; sub < metrics.n_sub; ++sub) {
            const float* src_ptr = (sub % 2 == 0) ? d_curr : d_next;
            float* dst_ptr       = (sub % 2 == 0) ? d_next : d_curr;
            KernelHeat3D_Global<<<grid_v3, block_v3, 0, stream_compute>>>(
                src_ptr, dst_ptr, d_mask, grid.nx, grid.ny, grid.nz,
                c_center, r, inv_1_plus_bh);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream_compute, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    }

    int spatial_stride = 1, time_stride = 1;
    ResolveOutputStrides(cfg, grid, spatial_stride, time_stride);

    std::ofstream f_xy, f_xz, f_yz;
    std::vector<float> buf_xy, buf_xz, buf_yz;
    std::vector<float> h_snap(total);
    int saved_frames = 0;

    if (write_slices) {
        EnsureDirectory(cfg.outdir);
        f_xy.open(cfg.outdir + "/slice_xy.bin", std::ios::binary);
        f_xz.open(cfg.outdir + "/slice_xz.bin", std::ios::binary);
        f_yz.open(cfg.outdir + "/slice_yz.bin", std::ios::binary);
    }

    const int total_steps = static_cast<int>(std::llround(cfg.t_stop / cfg.dt_out));
    const size_t idx_bot = grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_bot);
    const size_t idx_mid = grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_mid);
    const size_t idx_top = grid.idx(grid.probe_ix, grid.probe_iy, grid.probe_iz_top);

    metrics.probes.push_back(SampleProbes(grid, grid.T_init, 0.0));
    if (write_slices) {
        ExtractOrthogonalSlices(grid, grid.T_init, spatial_stride, buf_xy, buf_xz, buf_yz);
        f_xy.write(reinterpret_cast<const char*>(buf_xy.data()), buf_xy.size() * sizeof(float));
        f_xz.write(reinterpret_cast<const char*>(buf_xz.data()), buf_xz.size() * sizeof(float));
        f_yz.write(reinterpret_cast<const char*>(buf_yz.data()), buf_yz.size() * sizeof(float));
        saved_frames++;
    }

    float total_gpu_ms = 0.0f;

    for (int step = 1; step <= total_steps; ++step) {
        CUDA_CHECK(cudaEventRecord(ev_start, stream_compute));

        if (mode == CUDA_V3_GRAPH) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_compute));
        } else {
            for (int sub = 0; sub < metrics.n_sub; ++sub) {
                if (mode == CUDA_V2_SHARED25D) {
                    KernelHeat3D_Shared25D<<<grid_v2, block_v2, 0, stream_compute>>>(
                        d_curr, d_next, d_mask, grid.nx, grid.ny, grid.nz,
                        c_center, r, inv_1_plus_bh);
                } else {
                    KernelHeat3D_Global<<<grid_v1, block_v1, 0, stream_compute>>>(
                        d_curr, d_next, d_mask, grid.nx, grid.ny, grid.nz,
                        c_center, r, inv_1_plus_bh);
                }
                std::swap(d_curr, d_next);
            }
        }

        CUDA_CHECK(cudaEventRecord(ev_stop, stream_compute));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float step_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&step_ms, ev_start, ev_stop));
        total_gpu_ms += step_ms;

        double cur_t = step * cfg.dt_out;
        bool need_full_snap = write_slices && (step % time_stride == 0 || step == total_steps);
        ProbeRecord rec;

        if (need_full_snap) {
            CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_curr, bytes_T, cudaMemcpyDeviceToHost, stream_copy));
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            std::copy(h_pinned, h_pinned + total, h_snap.begin());
            rec = SampleProbes(grid, h_snap, cur_t);

            ExtractOrthogonalSlices(grid, h_snap, spatial_stride, buf_xy, buf_xz, buf_yz);
            f_xy.write(reinterpret_cast<const char*>(buf_xy.data()), buf_xy.size() * sizeof(float));
            f_xz.write(reinterpret_cast<const char*>(buf_xz.data()), buf_xz.size() * sizeof(float));
            f_yz.write(reinterpret_cast<const char*>(buf_yz.data()), buf_yz.size() * sizeof(float));
            saved_frames++;
        } else {
            // На промежуточных шагах пересылаем только 3 скалярных датчика (12 байт!)
            float tb = 0.0f, tm = 0.0f, tt = 0.0f;
            CUDA_CHECK(cudaMemcpy(&tb, d_curr + idx_bot, sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&tm, d_curr + idx_mid, sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&tt, d_curr + idx_top, sizeof(float), cudaMemcpyDeviceToHost));
            rec.t        = cur_t;
            rec.t_bottom = tb;
            rec.t_center = tm;
            rec.t_top    = tt;
            rec.t_mean   = metrics.probes.back().t_mean;
            rec.t_max    = metrics.probes.back().t_max;
        }

        metrics.probes.push_back(rec);
        if (metrics.t40_sec < 0.0 && rec.t_top >= cfg.target_temp) {
            metrics.t40_sec = cur_t;
        }
        if (cfg.show_progress) {
            PrintProgressBar(metrics.backend, step, total_steps, cur_t, rec.t_top, total_gpu_ms);
        }
    }

    T_final.resize(total);
    CUDA_CHECK(cudaMemcpy(T_final.data(), d_curr, bytes_T, cudaMemcpyDeviceToHost));
    metrics.elapsed_ms = static_cast<double>(total_gpu_ms);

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

    if (graph_exec) CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    if (graph)      CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_copy));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    CUDA_CHECK(cudaFree(d_curr));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_mask));

    return metrics;
}

// ============================================================================
// main
// Точка входа CUDA-версии. Запускает CPU-эталон (OpenMP на заданном числе потоков),
// затем CUDA v1 (Global Memory), CUDA v2 (2.5D Shared Memory) и CUDA v3
// (Coalesced 32x4x2 + CUDA Graph), сверяет точность и записывает результаты.
// Параметры:
//   argc, argv — флаги командной строки (см. --help).
// Возвращает:
//   0 при успешном завершении.
// ============================================================================
int main(int argc, char* argv[]) {
    Plate3DConfig cfg;
    if (!ParseCliArgs(argc, argv, cfg)) return 0;

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count == 0) {
        std::cerr << "Ошибка: CUDA-устройства не обнаружены.\n";
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    Grid3D grid = BuildGrid3D(cfg);
    std::cout << "=== 3D Моделирование теплопроводности на CUDA ===\n"
              << "GPU: " << prop.name << " (CC " << prop.major << "." << prop.minor
              << ", SM: " << prop.multiProcessorCount << ")\n"
              << "Пресет: " << cfg.preset
              << " | Пластина: " << cfg.width << " x " << cfg.height << " x " << cfg.depth << " мм\n"
              << "Нагреватель: " << (cfg.through_heater ? "сквозной (2D-режим)"
                                                        : (cfg.heater_z_max <= 1e-9 ? std::string("нижняя грань (z=0)") : ("заглублённый 0.." + std::to_string(static_cast<int>(cfg.heater_z_max)) + " мм")))
              << " | beta = " << cfg.beta << " 1/мм | ГУ по Z: " << cfg.z_faces_bc << "\n"
              << "Сетка: " << grid.nx << " x " << grid.ny << " x " << grid.nz
              << " (активных узлов: " << grid.active_inner << ")\n\n";

    // 1. CPU-эталон (OpenMP, по умолчанию 16 потоков)
    std::vector<float> T_cpu;
    SolverMetrics m_cpu = SolveExplicitCPU(cfg, grid, T_cpu, false);

    // 2. CUDA v1 (Global Memory 8x8x4)
    std::vector<float> T_v1;
    SolverMetrics m_v1 = SolveExplicitCUDA(cfg, grid, CUDA_V1_GLOBAL, T_v1, false);
    m_v1.max_abs_err = ComputeMaxAbsError(grid, T_cpu, T_v1);

    // 3. CUDA v2 (2.5D Shared Memory 32x8 + Z-register streaming)
    std::vector<float> T_v2;
    SolverMetrics m_v2 = SolveExplicitCUDA(cfg, grid, CUDA_V2_SHARED25D, T_v2, false);
    m_v2.max_abs_err = ComputeMaxAbsError(grid, T_cpu, T_v2);

    // 4. CUDA v3 (Coalesced 32x4x2 + CUDA Graph) — сохраняет срезы и probes.txt
    std::vector<float> T_v3;
    SolverMetrics m_v3 = SolveExplicitCUDA(cfg, grid, CUDA_V3_GRAPH, T_v3, cfg.save_output);
    m_v3.max_abs_err = ComputeMaxAbsError(grid, T_cpu, T_v3);

    auto fmt_t40 = [](double t40) {
        return (t40 >= 0.0) ? (std::to_string(static_cast<int>(t40)) + " с") : "не достигнута";
    };

    std::cout << "\n--- Сводка результатов ---\n" << std::fixed << std::setprecision(2)
              << "[" << m_cpu.backend << "] " << m_cpu.elapsed_ms << " мс | t(40°C)=" << fmt_t40(m_cpu.t40_sec)
              << " | T(низ/центр/верх)=" << m_cpu.probes.back().t_bottom << " / "
              << m_cpu.probes.back().t_center << " / " << m_cpu.probes.back().t_top << " °C\n"
              << "[" << m_v1.backend << "] " << m_v1.elapsed_ms << " мс | Ускорение: "
              << (m_cpu.elapsed_ms / std::max(1e-6, m_v1.elapsed_ms)) << "x | Ошибка: "
              << std::setprecision(6) << m_v1.max_abs_err << " °C\n" << std::setprecision(2)
              << "[" << m_v2.backend << "] " << m_v2.elapsed_ms << " мс | Ускорение: "
              << (m_cpu.elapsed_ms / std::max(1e-6, m_v2.elapsed_ms)) << "x | Ошибка: "
              << std::setprecision(6) << m_v2.max_abs_err << " °C\n" << std::setprecision(2)
              << "[" << m_v3.backend << "] " << m_v3.elapsed_ms << " мс | Ускорение: "
              << (m_cpu.elapsed_ms / std::max(1e-6, m_v3.elapsed_ms)) << "x | vs v1: "
              << (m_v1.elapsed_ms / std::max(1e-6, m_v3.elapsed_ms)) << "x | Ошибка: "
              << std::setprecision(6) << m_v3.max_abs_err << " °C\n";

    if (cfg.save_output) {
        EnsureDirectory(cfg.outdir);
        AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg, grid, m_cpu);
        AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg, grid, m_v1);
        AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg, grid, m_v2);
        AppendBenchmarkTxt(cfg.outdir + "/benchmarks.txt", cfg, grid, m_v3);
        std::cout << "\nРезультаты и срезы сохранены в папку: " << cfg.outdir << "\n";
    }
    return 0;
}
