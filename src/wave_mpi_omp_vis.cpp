// Визуализация MPI + OpenMP: полная копия принятой src/wave_mpi_omp.cpp + сбор полей.
// Для табличных замеров времени не используется (D24, D41).
// Схема и формулы — PROJECT_SPEC.md §2, разбиение и обмены — §4.1.
// Запуск: mpirun -n P ./wave_mpi_omp_vis N Lx Ly Lz T K out every stride   (L может быть pi)

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <omp.h>
#include <string>
#include <time.h>
#include <vector>

const double PI = 3.14159265358979323846;

struct Params {
    int N;
    double Lx, Ly, Lz;
    double T;
    int K;
    double hx, hy, hz;
    double tau;
    double at;
};

struct Block {
    MPI_Comm comm;
    int dims[3], coords[3];
    int minus[3], plus[3];
    int nx, ny, nz;       // число собственных узлов
    int sx, sy, sz;       // глобальный индекс первого собственного узла
};

// Локальные собственные индексы — 1..nx, 1..ny, 1..nz.
// Индексы 0 и n+1 — фиктивные слои; k меняется быстрее всего.
inline size_t idx(const Block& b, int i, int j, int k) {
    return ((size_t)i * (b.ny + 2) + j) * (b.nz + 2) + k;
}

bool make_block(Block& b, const Params& p, int procs) {
    b.dims[0] = b.dims[1] = b.dims[2] = 0;
    MPI_Dims_create(procs, 3, b.dims);
    std::swap(b.dims[0], b.dims[1]);  // наибольший множитель — по y (D48)
    const int total[3] = {p.N - 1, p.N, p.N - 1};
    for (int axis = 0; axis < 3; axis++)
        if (b.dims[axis] > total[axis]) return false;

    const int periods[3] = {0, 1, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 3, b.dims, periods, 0, &b.comm);
    int rank;
    MPI_Comm_rank(b.comm, &rank);
    MPI_Cart_coords(b.comm, rank, 3, b.coords);

    int size[3], start[3];
    for (int axis = 0; axis < 3; axis++) {
        const int q = total[axis] / b.dims[axis];
        const int r = total[axis] % b.dims[axis];
        const int c = b.coords[axis];
        size[axis] = q + (c < r);
        start[axis] = c * q + std::min(c, r) + (axis == 1 ? 0 : 1);
        MPI_Cart_shift(b.comm, axis, 1, &b.minus[axis], &b.plus[axis]);
    }
    b.nx = size[0]; b.ny = size[1]; b.nz = size[2];
    b.sx = start[0]; b.sy = start[1]; b.sz = start[2];
    return true;
}

struct Analytic {
    std::vector<double> X, Y, Z;
};

Analytic make_analytic(const Params& p, const Block& b) {
    Analytic a;
    a.X.resize(b.nx + 2);
    a.Y.resize(b.ny + 2);
    a.Z.resize(b.nz + 2);
    // Глобальные индексы и порядок арифметики такие же, как в wave_seq.
    for (int i = 1; i <= b.nx; i++)
        a.X[i] = sin(1 * PI * (b.sx + i - 1) * p.hx / p.Lx);
    for (int j = 1; j <= b.ny; j++)
        a.Y[j] = sin(2 * PI * (b.sy + j - 1) * p.hy / p.Ly);
    for (int k = 1; k <= b.nz; k++)
        a.Z[k] = sin(3 * PI * (b.sz + k - 1) * p.hz / p.Lz);
    return a;
}

int face_size(const Block& b, int axis) {
    if (axis == 0) return b.ny * b.nz;
    if (axis == 1) return b.nx * b.nz;
    return b.nx * b.ny;
}

// Буферы выделяются один раз до замера и используются для всех направлений.
struct Exchange {
    std::vector<double> send_low, send_high, recv_low, recv_high;
};

Exchange make_exchange(const Block& b) {
    Exchange e;
    const int count = std::max(face_size(b, 0), std::max(face_size(b, 1), face_size(b, 2)));
    e.send_low.resize(count); e.send_high.resize(count);
    e.recv_low.resize(count); e.recv_high.resize(count);
    return e;
}

// В грани передаются только собственные узлы: углы и рёбра фиктивных слоёв не нужны.
void pack_face(const std::vector<double>& u, const Block& b,
               int axis, int plane, std::vector<double>& buf) {
    size_t n = 0;
    if (axis == 0) {
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++)
                buf[n++] = u[idx(b, plane, j, k)];
    } else if (axis == 1) {
        for (int i = 1; i <= b.nx; i++)
            for (int k = 1; k <= b.nz; k++)
                buf[n++] = u[idx(b, i, plane, k)];
    } else {
        for (int i = 1; i <= b.nx; i++)
            for (int j = 1; j <= b.ny; j++)
                buf[n++] = u[idx(b, i, j, plane)];
    }
}

void unpack_face(std::vector<double>& u, const Block& b,
                 int axis, int plane, const std::vector<double>& buf) {
    size_t n = 0;
    if (axis == 0) {
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++)
                u[idx(b, plane, j, k)] = buf[n++];
    } else if (axis == 1) {
        for (int i = 1; i <= b.nx; i++)
            for (int k = 1; k <= b.nz; k++)
                u[idx(b, i, plane, k)] = buf[n++];
    } else {
        for (int i = 1; i <= b.nx; i++)
            for (int j = 1; j <= b.ny; j++)
                u[idx(b, i, j, plane)] = buf[n++];
    }
}

void exchange_faces(std::vector<double>& u, const Block& b, Exchange& e) {
    const int size[3] = {b.nx, b.ny, b.nz};
    for (int axis = 0; axis < 3; axis++) {
        const int count = face_size(b, axis);
        pack_face(u, b, axis, 1, e.send_low);
        pack_face(u, b, axis, size[axis], e.send_high);
        MPI_Sendrecv(e.send_low.data(), count, MPI_DOUBLE, b.minus[axis], 2 * axis,
                     e.recv_high.data(), count, MPI_DOUBLE, b.plus[axis], 2 * axis,
                     b.comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(e.send_high.data(), count, MPI_DOUBLE, b.plus[axis], 2 * axis + 1,
                     e.recv_low.data(), count, MPI_DOUBLE, b.minus[axis], 2 * axis + 1,
                     b.comm, MPI_STATUS_IGNORE);
        // MPI_PROC_NULL оставляет физическую граничную грань нулевой.
        if (b.minus[axis] != MPI_PROC_NULL)
            unpack_face(u, b, axis, 0, e.recv_low);
        if (b.plus[axis] != MPI_PROC_NULL)
            unpack_face(u, b, axis, size[axis] + 1, e.recv_high);
    }
}

inline double laplace(const std::vector<double>& u, const Params& p,
                      const Block& b, int i, int j, int k) {
    const double c = u[idx(b, i, j, k)];
    const double dx = u[idx(b, i - 1, j, k)] - 2 * c + u[idx(b, i + 1, j, k)];
    const double dy = u[idx(b, i, j - 1, k)] - 2 * c + u[idx(b, i, j + 1, k)];
    const double dz = u[idx(b, i, j, k - 1)] - 2 * c + u[idx(b, i, j, k + 1)];
    return dx / (p.hx * p.hx) + dy / (p.hy * p.hy) + dz / (p.hz * p.hz);
}

void init_u0(std::vector<double>& u0, const Block& b, const Analytic& a) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= b.nx; i++)
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++)
                u0[idx(b, i, j, k)] = a.X[i] * a.Y[j] * a.Z[k];
}

void init_u1(std::vector<double>& u1, const std::vector<double>& u0,
             const Params& p, const Block& b) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= b.nx; i++)
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++)
                u1[idx(b, i, j, k)] = u0[idx(b, i, j, k)]
                                      + 0.5 * p.tau * p.tau * laplace(u0, p, b, i, j, k);
}

void step(std::vector<double>& u_next, const std::vector<double>& u_cur,
          const std::vector<double>& u_prev, const Params& p, const Block& b) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= b.nx; i++)
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++) {
                const size_t c = idx(b, i, j, k);
                u_next[c] = 2 * u_cur[c] - u_prev[c] + p.tau * p.tau * laplace(u_cur, p, b, i, j, k);
            }
}

double max_error(const std::vector<double>& u, const Params& p,
                 const Block& b, const Analytic& a, double t) {
    const double ct = cos(p.at * t);
    double err = 0;
    #pragma omp parallel for collapse(2) schedule(static) reduction(max: err)
    for (int i = 1; i <= b.nx; i++)
        for (int j = 1; j <= b.ny; j++)
            for (int k = 1; k <= b.nz; k++) {
                const double e = fabs(u[idx(b, i, j, k)] - a.X[i] * a.Y[j] * a.Z[k] * ct);
                if (e > err) err = e;
            }
    return err;
}

// Сбор выбранных узлов на ранге 0. Полное расчётное поле не собирается.
// Формат float32 и порядок i,j,k (k быстрее всего) совпадают с wave_vis.
struct Dump {
    int rank, every, stride, points;
    FILE *fu, *ferr;
    std::vector<size_t> local_indices;
    std::vector<int> counts, offsets, global_indices, layers;
    std::vector<double> send, received, grid, X, Y, Z;
    std::vector<float> values, errors;
};

void output_error(const Block& b, const char* message) {
    fprintf(stderr, "error: %s\n", message);
    MPI_Abort(b.comm, 1);  // ошибка записи на root не оставляет другие ранги в ожидании
}

Dump make_dump(const Params& p, const Block& b, int procs,
               const std::string& out, int every, int stride) {
    Dump d;
    MPI_Comm_rank(b.comm, &d.rank);
    d.every = every; d.stride = stride; d.points = p.N / stride + 1;
    d.fu = d.ferr = NULL;
    std::vector<int> selected;
    for (int i = 1; i <= b.nx; i++) {
        const int gi = b.sx + i - 1;
        if (gi % stride != 0) continue;
        for (int j = 1; j <= b.ny; j++) {
            const int gj = b.sy + j - 1;
            if (gj % stride != 0) continue;
            for (int k = 1; k <= b.nz; k++) {
                const int gk = b.sz + k - 1;
                if (gk % stride != 0) continue;
                d.local_indices.push_back(idx(b, i, j, k));
                selected.push_back(((gi / stride) * d.points + gj / stride) * d.points + gk / stride);
            }
        }
    }
    const int count = (int)selected.size();
    d.send.resize(count);
    if (d.rank == 0) {
        d.counts.resize(procs); d.offsets.resize(procs);
        d.fu = fopen((out + "_u.bin").c_str(), "wb");
        d.ferr = fopen((out + "_err.bin").c_str(), "wb");
        if (!d.fu || !d.ferr) output_error(b, "cannot open visualization output files");
    }
    MPI_Gather(&count, 1, MPI_INT, d.counts.data(), 1, MPI_INT, 0, b.comm);
    if (d.rank == 0) {
        int total = 0;
        for (int r = 0; r < procs; r++) {
            d.offsets[r] = total;
            total += d.counts[r];
        }
        d.global_indices.resize(total); d.received.resize(total);
        const size_t size = (size_t)d.points * d.points * d.points;
        d.grid.resize(size, 0.0);  // физические границы x/z остаются нулевыми
        d.values.resize(size); d.errors.resize(size);
        d.X.resize(d.points); d.Y.resize(d.points); d.Z.resize(d.points);
        for (int i = 0; i < d.points; i++) {
            const int g = i * stride;
            d.X[i] = sin(1 * PI * g * p.hx / p.Lx);
            d.Y[i] = sin(2 * PI * g * p.hy / p.Ly);
            d.Z[i] = sin(3 * PI * g * p.hz / p.Lz);
        }
    }
    // Соответствие локальных значений глобальным узлам передаётся один раз.
    MPI_Gatherv(selected.data(), count, MPI_INT, d.global_indices.data(),
                d.counts.data(), d.offsets.data(), MPI_INT, 0, b.comm);
    return d;
}

void dump_layer(Dump& d, const std::vector<double>& u,
                const Params& p, const Block& b, int n) {
    if (n % d.every != 0) return;
    for (size_t m = 0; m < d.local_indices.size(); m++)
        d.send[m] = u[d.local_indices[m]];
    MPI_Gatherv(d.send.data(), (int)d.send.size(), MPI_DOUBLE, d.received.data(),
                d.counts.data(), d.offsets.data(), MPI_DOUBLE, 0, b.comm);
    if (d.rank != 0) return;
    for (size_t m = 0; m < d.received.size(); m++)
        d.grid[d.global_indices[m]] = d.received[m];
    // Дубликат j=N не принадлежит MPI-рангам: восстанавливаем его из j=0.
    for (int i = 0; i < d.points; i++)
        for (int k = 0; k < d.points; k++)
            d.grid[((size_t)i * d.points + d.points - 1) * d.points + k] =
                d.grid[(size_t)i * d.points * d.points + k];
    const double ct = cos(p.at * n * p.tau);
    size_t m = 0;
    for (int i = 0; i < d.points; i++)
        for (int j = 0; j < d.points; j++)
            for (int k = 0; k < d.points; k++, m++) {
                d.values[m] = (float)d.grid[m];
                // Ошибка считается из double до преобразования к float32.
                d.errors[m] = (float)(d.grid[m] - d.X[i] * d.Y[j] * d.Z[k] * ct);
            }
    const size_t size = d.values.size();
    if (fwrite(d.values.data(), sizeof(float), size, d.fu) != size ||
        fwrite(d.errors.data(), sizeof(float), size, d.ferr) != size)
        output_error(b, "cannot write visualization frame");
    d.layers.push_back(n);
}

void finish_dump(const std::string& out, const Dump& d,
                 const Params& p, const Block& b, int procs, int threads) {
    if (d.rank != 0) return;
    const int close_u = fclose(d.fu), close_err = fclose(d.ferr);
    if (close_u != 0 || close_err != 0) output_error(b, "cannot close visualization files");
    FILE* f = fopen((out + ".txt").c_str(), "w");
    if (!f) output_error(b, "cannot open visualization header");
    fprintf(f, "prog=mpi_omp_vis\nprocs=%d\nthreads=%d\n", procs, threads);
    fprintf(f, "N=%d\nstride=%d\nP=%d\nLx=%.17g\nLy=%.17g\nLz=%.17g\nT=%.17g\nK=%d\ntau=%.17g\nat=%.17g\n",
            p.N, d.stride, d.points, p.Lx, p.Ly, p.Lz, p.T, p.K, p.tau, p.at);
    fprintf(f, "frames=%d\nlayers=", (int)d.layers.size());
    for (size_t m = 0; m < d.layers.size(); m++)
        fprintf(f, "%d%s", d.layers[m], m + 1 < d.layers.size() ? " " : "\n");
    const bool failed = ferror(f);
    if (fclose(f) != 0 || failed) output_error(b, "cannot write visualization header");
}

double parse_length(const char* s) {
    return strcmp(s, "pi") == 0 ? PI : atof(s);
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "error: rank %d: MPI_THREAD_FUNNELED required, provided=%d\n", rank, provided);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    // MPI вызывается только основной нитью, вне всех parallel-регионов.
    omp_set_dynamic(0);

    if (argc != 10) {
        if (rank == 0)
            fprintf(stderr, "usage: %s N Lx Ly Lz T K out every stride   (L may be 'pi')\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    Params p;
    p.N  = atoi(argv[1]);
    p.Lx = parse_length(argv[2]);
    p.Ly = parse_length(argv[3]);
    p.Lz = parse_length(argv[4]);
    p.T  = atof(argv[5]);
    p.K  = atoi(argv[6]);
    const std::string out = argv[7];
    const int every = atoi(argv[8]), stride = atoi(argv[9]);
    if (p.N < 2 || p.K < 2 || p.T <= 0 || p.Lx <= 0 || p.Ly <= 0 || p.Lz <= 0
        || !std::isfinite(p.T) || !std::isfinite(p.Lx)
        || !std::isfinite(p.Ly) || !std::isfinite(p.Lz)) {
        if (rank == 0)
            fprintf(stderr, "error: need N >= 2, K >= 2, T > 0, Lx, Ly, Lz > 0 (finite)\n");
        MPI_Finalize();
        return 1;
    }
    if (every < 1 || stride < 1 || p.N % stride != 0) {
        if (rank == 0)
            fprintf(stderr, "error: need every >= 1, stride >= 1, N divisible by stride\n");
        MPI_Finalize();
        return 1;
    }
    const size_t points = (size_t)p.N / stride + 1;
    if (points > (size_t)INT_MAX / points / points) {
        if (rank == 0) fprintf(stderr, "error: sampled grid exceeds MPI int counts\n");
        MPI_Finalize();
        return 1;
    }
    p.hx = p.Lx / p.N;
    p.hy = p.Ly / p.N;
    p.hz = p.Lz / p.N;
    p.tau = p.T / p.K;
    p.at = PI * sqrt(1 / (p.Lx * p.Lx) + 4 / (p.Ly * p.Ly) + 9 / (p.Lz * p.Lz));
    const double tau_max = 1 / sqrt(1 / (p.hx * p.hx) + 1 / (p.hy * p.hy) + 1 / (p.hz * p.hz));
    const double courant = p.tau / tau_max;
    if (courant > 1) {
        if (rank == 0)
            fprintf(stderr, "error: unstable, tau = %g > tau_max = %g\n", p.tau, tau_max);
        MPI_Finalize();
        return 1;
    }
    Block b;
    if (!make_block(b, p, procs)) {
        if (rank == 0)
            fprintf(stderr, "error: process grid %dx%dx%d creates empty blocks for N=%d\n",
                    b.dims[0], b.dims[1], b.dims[2], p.N);
        MPI_Finalize();
        return 1;
    }

    const size_t size = (size_t)(b.nx + 2) * (b.ny + 2) * (b.nz + 2);
    std::vector<double> u_prev(size, 0.0), u_cur(size, 0.0), u_next(size, 0.0);
    const Analytic a = make_analytic(p, b);
    Exchange e = make_exchange(b);

    // Фактическое число нитей фиксируем до таймера и проверяем между рангами.
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    omp_set_num_threads(threads);
    int min_threads, max_threads;
    MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, b.comm);
    MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, b.comm);
    if (min_threads != max_threads) {
        if (rank == 0) fprintf(stderr, "error: OpenMP thread counts differ between MPI ranks\n");
        MPI_Comm_free(&b.comm);
        MPI_Finalize();
        return 1;
    }

    Dump d = make_dump(p, b, procs, out, every, stride);

    MPI_Barrier(b.comm);  // единственный барьер, до замера (D49)
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    init_u0(u_prev, b, a);
    dump_layer(d, u_prev, p, b, 0);
    exchange_faces(u_prev, b, e);
    init_u1(u_cur, u_prev, p, b);
    dump_layer(d, u_cur, p, b, 1);
    double err_max = std::max(max_error(u_prev, p, b, a, 0), max_error(u_cur, p, b, a, p.tau));
    double err_n = 0;
    for (int n = 1; n < p.K; n++) {
        exchange_faces(u_cur, b, e);
        step(u_next, u_cur, u_prev, p, b);
        u_prev.swap(u_cur);
        u_cur.swap(u_next);
        dump_layer(d, u_cur, p, b, n + 1);
        err_n = max_error(u_cur, p, b, a, (n + 1) * p.tau);
        if (err_n > err_max) err_max = err_n;
    }
    // max по процессам и по времени можно поменять местами (D50).
    const double local_errors[2] = {err_max, err_n};
    double errors[2];
    MPI_Allreduce(local_errors, errors, 2, MPI_DOUBLE, MPI_MAX, b.comm);
    clock_gettime(CLOCK_MONOTONIC, &end);
    const double local_time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
    double time;
    MPI_Reduce(&local_time, &time, 1, MPI_DOUBLE, MPI_MAX, 0, b.comm);

    finish_dump(out, d, p, b, procs, threads);
    if (rank == 0)
        printf("RESULT prog=mpi_omp_vis procs=%d threads=%d N=%d Lx=%.6f Ly=%.6f Lz=%.6f T=%g K=%d tau=%g "
               "courant=%.3f time=%.4f err_max=%.6e err_final=%.6e\n",
               procs, threads, p.N, p.Lx, p.Ly, p.Lz, p.T, p.K, p.tau, courant, time, errors[0], errors[1]);
    MPI_Comm_free(&b.comm);
    MPI_Finalize();
    return 0;
}
