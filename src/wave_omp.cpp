// OpenMP-программа (этап 2): копия src/wave_seq.cpp + директивы OpenMP.
// Число нитей задаётся переменной окружения OMP_NUM_THREADS.
// 3D волновое уравнение u_tt = Δu в [0,Lx]x[0,Ly]x[0,Lz], вариант 3:
//   x — условия 1-го рода, y — периодические, z — условия 1-го рода.
// Схема «крест», формулы — PROJECT_SPEC.md §2.
//
// Запуск: OMP_NUM_THREADS=4 ./wave_omp N Lx Ly Lz T K     (L можно задать словом pi)
//
// Распараллелены все циклы по узлам: «parallel for collapse(2)» делит пары (i, j)
// поровну между нитями (schedule(static)), каждая нить проходит свой кусок целиком по k.
// Каждый узел нового слоя считается ровно одной нитью и зависит только от старых слоёв,
// поэтому синхронизация не нужна, а результат побитово совпадает с wave_seq.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <time.h>
#include <vector>

const double PI = 3.14159265358979323846;

struct Params {
    int N;              // число интервалов по каждой оси, узлы 0..N
    double Lx, Ly, Lz;  // размеры области
    double T;           // конечное время
    int K;              // число шагов по времени
    double hx, hy, hz;  // шаги по пространству: hx = Lx / N и т.д.
    double tau;         // шаг по времени, tau = T / K
    double at;          // a_t из аналитического решения
};

// Индекс узла (i, j, k) в одномерном массиве; k меняется быстрее всего.
inline size_t idx(int N, int i, int j, int k) {
    return ((size_t)i * (N + 1) + j) * (N + 1) + k;
}

// Аналитическое решение раскладывается по осям:
//   u_a = X[i] * Y[j] * Z[k] * cos(at * t)
struct Analytic {
    std::vector<double> X, Y, Z;
};

Analytic make_analytic(const Params& p) {
    Analytic a;
    a.X.resize(p.N + 1);
    a.Y.resize(p.N + 1);
    a.Z.resize(p.N + 1);
    for (int i = 0; i <= p.N; i++) {
        a.X[i] = sin(1 * PI * i * p.hx / p.Lx);
        a.Y[i] = sin(2 * PI * i * p.hy / p.Ly);
        a.Z[i] = sin(3 * PI * i * p.hz / p.Lz);
    }
    return a;
}

// Разностный лапласиан в узле (i, j, k).
// По y периодичность: сосед слева от j = 0 — узел N-1;
// сосед справа от j = N-1 — узел N, который всегда равен узлу 0.
inline double laplace(const std::vector<double>& u, const Params& p, int i, int j, int k) {
    const int N = p.N;
    const int jm = (j == 0) ? N - 1 : j - 1;
    const int jp = j + 1;
    const double c = u[idx(N, i, j, k)];
    const double dx = u[idx(N, i - 1, j, k)] - 2 * c + u[idx(N, i + 1, j, k)];
    const double dy = u[idx(N, i, jm, k)]    - 2 * c + u[idx(N, i, jp, k)];
    const double dz = u[idx(N, i, j, k - 1)] - 2 * c + u[idx(N, i, j, k + 1)];
    return dx / (p.hx * p.hx) + dy / (p.hy * p.hy) + dz / (p.hz * p.hz);
}

// Периодичность по y: плоскость j = N — копия плоскости j = 0.
void copy_periodic_plane(std::vector<double>& u, const Params& p) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i <= p.N; i++)
        for (int k = 0; k <= p.N; k++)
            u[idx(p.N, i, p.N, k)] = u[idx(p.N, i, 0, k)];
}

// Неизвестные узлы: i = 1..N-1, j = 0..N-1, k = 1..N-1.
// Граничные узлы i, k ∈ {0, N} всегда равны нулю (массивы заполнены нулями при создании).

// (10): u0 = φ
void init_u0(std::vector<double>& u0, const Params& p, const Analytic& a) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < p.N; i++)
        for (int j = 0; j < p.N; j++)
            for (int k = 1; k < p.N; k++)
                u0[idx(p.N, i, j, k)] = a.X[i] * a.Y[j] * a.Z[k];
    copy_periodic_plane(u0, p);
}

// (12): u1 = u0 + tau^2/2 * Δh u0
void init_u1(std::vector<double>& u1, const std::vector<double>& u0, const Params& p) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < p.N; i++)
        for (int j = 0; j < p.N; j++)
            for (int k = 1; k < p.N; k++)
                u1[idx(p.N, i, j, k)] = u0[idx(p.N, i, j, k)]
                                      + 0.5 * p.tau * p.tau * laplace(u0, p, i, j, k);
    copy_periodic_plane(u1, p);
}

// Схема «крест»: u_next = 2 u_cur - u_prev + tau^2 * Δh u_cur
void step(std::vector<double>& u_next, const std::vector<double>& u_cur,
          const std::vector<double>& u_prev, const Params& p) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < p.N; i++)
        for (int j = 0; j < p.N; j++)
            for (int k = 1; k < p.N; k++) {
                const size_t c = idx(p.N, i, j, k);
                u_next[c] = 2 * u_cur[c] - u_prev[c] + p.tau * p.tau * laplace(u_cur, p, i, j, k);
            }
    copy_periodic_plane(u_next, p);
}

// Максимум |u - u_a| по неизвестным узлам на слое t.
// На граничных узлах и u, и u_a равны нулю, плоскость j = N повторяет j = 0.
double max_error(const std::vector<double>& u, const Params& p, const Analytic& a, double t) {
    const double ct = cos(p.at * t);
    double err = 0;
    // reduction(max: err): у каждой нити свой максимум, в конце берётся наибольший
    #pragma omp parallel for collapse(2) schedule(static) reduction(max: err)
    for (int i = 1; i < p.N; i++)
        for (int j = 0; j < p.N; j++)
            for (int k = 1; k < p.N; k++) {
                const double e = fabs(u[idx(p.N, i, j, k)] - a.X[i] * a.Y[j] * a.Z[k] * ct);
                if (e > err) err = e;
            }
    return err;
}

// Длина стороны: число или слово pi.
double parse_length(const char* s) {
    return strcmp(s, "pi") == 0 ? PI : atof(s);
}

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s N Lx Ly Lz T K   (L may be 'pi')\n", argv[0]);
        return 1;
    }
    Params p;
    p.N  = atoi(argv[1]);
    p.Lx = parse_length(argv[2]);
    p.Ly = parse_length(argv[3]);
    p.Lz = parse_length(argv[4]);
    p.T  = atof(argv[5]);
    p.K  = atoi(argv[6]);

    if (p.N < 2 || p.K < 2 || p.T <= 0 || p.Lx <= 0 || p.Ly <= 0 || p.Lz <= 0) {
        fprintf(stderr, "error: need N >= 2, K >= 2, T > 0, Lx, Ly, Lz > 0\n");
        return 1;
    }
    p.hx  = p.Lx / p.N;
    p.hy  = p.Ly / p.N;
    p.hz  = p.Lz / p.N;
    p.tau = p.T / p.K;
    p.at  = PI * sqrt(1 / (p.Lx * p.Lx) + 4 / (p.Ly * p.Ly) + 9 / (p.Lz * p.Lz));

    // Условие устойчивости: tau^2 * (1/hx^2 + 1/hy^2 + 1/hz^2) <= 1
    const double tau_max = 1 / sqrt(1 / (p.hx * p.hx) + 1 / (p.hy * p.hy) + 1 / (p.hz * p.hz));
    const double courant = p.tau / tau_max;
    if (courant > 1) {
        fprintf(stderr, "error: unstable, tau = %g > tau_max = %g\n", p.tau, tau_max);
        return 1;
    }

    const size_t size = (size_t)(p.N + 1) * (p.N + 1) * (p.N + 1);
    std::vector<double> u_prev(size, 0.0), u_cur(size, 0.0), u_next(size, 0.0);
    const Analytic a = make_analytic(p);

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    init_u0(u_prev, p, a);
    init_u1(u_cur, u_prev, p);
    double err_max = std::max(max_error(u_prev, p, a, 0), max_error(u_cur, p, a, p.tau));
    double err_n = 0;

    for (int n = 1; n < p.K; n++) {
        step(u_next, u_cur, u_prev, p);
        u_prev.swap(u_cur);   // теперь u_prev = слой n
        u_cur.swap(u_next);   // теперь u_cur  = слой n+1
        err_n = max_error(u_cur, p, a, (n + 1) * p.tau);
        if (err_n > err_max) err_max = err_n;
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    const double time = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;

    printf("RESULT prog=omp procs=1 threads=%d N=%d Lx=%.6f Ly=%.6f Lz=%.6f T=%g K=%d tau=%g "
           "courant=%.3f time=%.4f err_max=%.6e err_final=%.6e\n",
           omp_get_max_threads(), p.N, p.Lx, p.Ly, p.Lz, p.T, p.K, p.tau, courant, time, err_max, err_n);
    return 0;
}
