// Полная копия CUDA-визуализатора для измерений: time = time_total - time_io.
// Выборка, GPU->CPU, сбор/преобразование кадров входят; fwrite/fflush/close/header вычитаются.
// Один CPU-процесс, одна/две GPU; разбиение независимых узлов по y.
// ./wave_cuda_vis_timed N Lx Ly Lz T K out every stride [gpus=1|2].
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cerrno>
#include <limits>
#include <string>
#include <time.h>
#include <vector>

const double PI = 3.14159265358979323846;

struct Params {
    int N;
    double Lx, Ly, Lz, T;
    int K;
    double hx, hy, hz, tau, at;
};
struct Grid { int N, ny, sy; };
struct Factors { double *X, *Y, *Z; };
struct Slab {
    int device;
    Grid grid;
    dim3 blocks, threads;
    size_t elements, partial_count, face_count;
    double *prev, *cur, *next, *partial, *reduced, *errors;
    double *send_low, *send_high, *recv_low, *recv_high;
    double *host_low, *host_high;
    Factors a;
    cudaStream_t stream;
};

void checked(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "CUDA_ERROR operation=%s code=%d message=%s\n",
                operation, (int)rc, cudaGetErrorString(rc));
        exit(1);
    }
}
#define CUDA(call) checked((call), #call)

size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) {
        fprintf(stderr, "error: grid size overflows size_t\n"); exit(1);
    }
    return a * b;
}

__host__ __device__ inline size_t idx(Grid g, int i, int j, int k) {
    return ((size_t)i * (g.ny + 2) + j) * (g.N + 1) + k;
}

__device__ double laplace(const double* u, Params p, Grid g, int i, int j, int k) {
    const double c = u[idx(g, i, j, k)];
    const double dx = u[idx(g, i-1, j, k)] - 2*c + u[idx(g, i+1, j, k)];
    const double dy = u[idx(g, i, j-1, k)] - 2*c + u[idx(g, i, j+1, k)];
    const double dz = u[idx(g, i, j, k-1)] - 2*c + u[idx(g, i, j, k+1)];
    return dx/(p.hx*p.hx) + dy/(p.hy*p.hy) + dz/(p.hz*p.hz);
}

__global__ void init_u0(double* u, Grid g, Factors a) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i < g.N && j <= g.ny && k < g.N)
        u[idx(g,i,j,k)] = a.X[i] * a.Y[g.sy+j-1] * a.Z[k];
}

__global__ void init_u1(double* u1, const double* u0, Params p, Grid g) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i < g.N && j <= g.ny && k < g.N)
        u1[idx(g,i,j,k)] = u0[idx(g,i,j,k)] + 0.5*p.tau*p.tau*laplace(u0,p,g,i,j,k);
}

__global__ void step(double* next, const double* cur, const double* prev, Params p, Grid g) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i < g.N && j <= g.ny && k < g.N) {
        const size_t c = idx(g,i,j,k);
        next[c] = 2*cur[c] - prev[c] + p.tau*p.tau*laplace(cur,p,g,i,j,k);
    }
}

// Без раннего выхода: все нити блока участвуют в __syncthreads.
__global__ void error_partial(const double* u, Grid g, Factors a,
                              double ct, double* partial) {
    __shared__ double values[512];
    const int tid = threadIdx.x + blockDim.x*(threadIdx.y + blockDim.y*threadIdx.z);
    const int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    double e = 0;
    if (i < g.N && j <= g.ny && k < g.N) {
        e = fabs(u[idx(g,i,j,k)] - a.X[i]*a.Y[g.sy+j-1]*a.Z[k]*ct);
        if (!isfinite(e)) e = INFINITY;
    }
    values[tid] = e;
    __syncthreads();
    const int count = blockDim.x*blockDim.y*blockDim.z;
    for (int d = count/2; d > 0; d /= 2) {
        if (tid < d && values[tid+d] > values[tid]) values[tid] = values[tid+d];
        __syncthreads();
    }
    if (tid == 0) {
        const size_t b = ((size_t)blockIdx.z*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x;
        partial[b] = values[0];
    }
}

__global__ void reduce_max(const double* input, double* output, size_t n) {
    __shared__ double values[256];
    const unsigned tid = threadIdx.x;
    const size_t k = (size_t)blockIdx.x*blockDim.x + tid;
    values[tid] = k < n ? input[k] : 0;
    __syncthreads();
    for (int d = 128; d > 0; d /= 2) {
        if (tid < (unsigned)d && values[tid+d] > values[tid]) values[tid] = values[tid+d];
        __syncthreads();
    }
    if (tid == 0) output[blockIdx.x] = values[0];
}

__global__ void accumulate_error(const double* current, double* errors) {
    if (*current > errors[0]) errors[0] = *current;
    errors[1] = *current;
}

void max_error(Slab& s, const Params& p, double t, const double* u) {
    CUDA(cudaSetDevice(s.device));
    error_partial<<<s.blocks,s.threads,0,s.stream>>>(u,s.grid,s.a,cos(p.at*t),s.partial);
    CUDA(cudaGetLastError());
    size_t n = s.partial_count;
    double *input = s.partial, *output = s.reduced;
    while (n > 1) {
        const size_t count = (n+255)/256;
        reduce_max<<<(unsigned)count,256,0,s.stream>>>(input,output,n);
        CUDA(cudaGetLastError());
        n = count;
        std::swap(input,output);
    }
    accumulate_error<<<1,1,0,s.stream>>>(input,s.errors);
    CUDA(cudaGetLastError());
}

// Периодическая ось y. Для одной GPU — локальное копирование двух halo.
__global__ void periodic(double* u, Grid g, size_t count) {
    const size_t m = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (m < count) {
        const int i = m/(g.N-1)+1, k = m%(g.N-1)+1;
        u[idx(g,i,0,k)] = u[idx(g,i,g.ny,k)];
        u[idx(g,i,g.ny+1,k)] = u[idx(g,i,1,k)];
    }
}

__global__ void pack_faces(const double* u, Grid g, size_t count, double* low, double* high) {
    const size_t m = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (m < count) {
        const int i = m/(g.N-1)+1, k = m%(g.N-1)+1;
        low[m] = u[idx(g,i,1,k)]; high[m] = u[idx(g,i,g.ny,k)];
    }
}

__global__ void unpack_faces(double* u, Grid g, size_t count, const double* low, const double* high) {
    const size_t m = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (m < count) {
        const int i = m/(g.N-1)+1, k = m%(g.N-1)+1;
        u[idx(g,i,0,k)] = low[m]; u[idx(g,i,g.ny+1,k)] = high[m];
    }
}

void synchronize(std::vector<Slab>& slabs) {
    for (size_t d=0; d<slabs.size(); d++) {
        CUDA(cudaSetDevice(slabs[d].device));
        CUDA(cudaStreamSynchronize(slabs[d].stream));
    }
}

void exchange(std::vector<Slab>& slabs, bool initial, bool peer) {
    for (size_t d=0; d<slabs.size(); d++) {
        Slab& s = slabs[d];
        CUDA(cudaSetDevice(s.device));
        double* u = initial ? s.prev : s.cur;
        const unsigned blocks = (unsigned)((s.face_count+255)/256);
        if (slabs.size()==1)
            periodic<<<blocks,256,0,s.stream>>>(u,s.grid,s.face_count);
        else
            pack_faces<<<blocks,256,0,s.stream>>>(u,s.grid,s.face_count,s.send_low,s.send_high);
        CUDA(cudaGetLastError());
    }
    if (slabs.size()==1) return;
    synchronize(slabs); // источники обеих GPU готовы
    if (!peer) {
        for (size_t d=0; d<slabs.size(); d++) {
            Slab& s = slabs[d];
            CUDA(cudaSetDevice(s.device));
            CUDA(cudaMemcpyAsync(s.host_low,s.send_low,s.face_count*sizeof(double),cudaMemcpyDeviceToHost,s.stream));
            CUDA(cudaMemcpyAsync(s.host_high,s.send_high,s.face_count*sizeof(double),cudaMemcpyDeviceToHost,s.stream));
        }
        synchronize(slabs); // оба portable host-буфера готовы
    }
    for (size_t d=0; d<slabs.size(); d++) {
        Slab& s = slabs[d]; Slab& other = slabs[1-d];
        CUDA(cudaSetDevice(s.device));
        const size_t bytes = s.face_count*sizeof(double);
        if (peer) {
            CUDA(cudaMemcpyPeerAsync(s.recv_low,s.device,other.send_high,other.device,bytes,s.stream));
            CUDA(cudaMemcpyPeerAsync(s.recv_high,s.device,other.send_low,other.device,bytes,s.stream));
        } else {
            CUDA(cudaMemcpyAsync(s.recv_low,other.host_high,bytes,cudaMemcpyHostToDevice,s.stream));
            CUDA(cudaMemcpyAsync(s.recv_high,other.host_low,bytes,cudaMemcpyHostToDevice,s.stream));
        }
    }
    // Peer-источники нельзя перезаписать, пока вторая GPU ещё читает их.
    if (peer) synchronize(slabs);
    for (size_t d=0; d<slabs.size(); d++) {
        Slab& s = slabs[d];
        CUDA(cudaSetDevice(s.device));
        double* u = initial ? s.prev : s.cur;
        unpack_faces<<<(unsigned)((s.face_count+255)/256),256,0,s.stream>>>
            (u,s.grid,s.face_count,s.recv_low,s.recv_high);
        CUDA(cudaGetLastError());
    }
}


// Выборка в глобальном порядке i,j,k. Каждому j принадлежит ровно одна GPU;
// периодическая плоскость j=N читается у владельца j=0, не из halo.
__global__ void sample_frame(const double* u, Grid g, int points, int stride,
                             size_t count, double* sampled) {
    const size_t m=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (m>=count) return;
    const int k=(m%points)*stride;
    int j=((m/points)%points)*stride;
    const int i=(m/((size_t)points*points))*stride;
    if (j==g.N) j=0;
    sampled[m]=(j>=g.sy && j<g.sy+g.ny) ? u[idx(g,i,j-g.sy+1,k)] : 0.0;
}

struct Dump {
    int every, stride, points;
    double io_seconds;
    size_t count;
    FILE *fu, *ferr;
    std::vector<int> layers, owners;
    std::vector<double*> device, received;
    std::vector<float> values, errors;
};

double monotonic_seconds() {
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC,&stamp)!=0) { perror("clock_gettime"); exit(1); }
    return stamp.tv_sec+stamp.tv_nsec*1e-9;
}

void output_error(const char* message) {
    fprintf(stderr,"error: %s\n",message); exit(1);
}

Dump make_dump(const Params& p, const std::vector<Slab>& slabs,
               const std::string& out, int every, int stride) {
    Dump d; d.io_seconds=0;
    d.every=every; d.stride=stride; d.points=p.N/stride+1;
    d.count=product(product((size_t)d.points,d.points),d.points);
    d.fu=fopen((out+"_u.bin").c_str(),"wb");
    d.ferr=fopen((out+"_err.bin").c_str(),"wb");
    if (!d.fu || !d.ferr) output_error("cannot open visualization files");
    d.values.resize(d.count); d.errors.resize(d.count);
    d.device.resize(slabs.size()); d.received.resize(slabs.size());
    d.owners.resize(d.points,-1);
    for (int j=0; j<d.points; j++) {
        const int gj=j==d.points-1 ? 0 : j*stride;
        for (size_t gpu=0; gpu<slabs.size(); gpu++) {
            const Grid g=slabs[gpu].grid;
            if (gj>=g.sy && gj<g.sy+g.ny) d.owners[j]=(int)gpu;
        }
        if (d.owners[j]<0) output_error("sampled plane has no GPU owner");
    }
    for (size_t gpu=0; gpu<slabs.size(); gpu++) {
        CUDA(cudaSetDevice(slabs[gpu].device));
        CUDA(cudaMalloc((void**)&d.device[gpu],product(d.count,sizeof(double))));
        CUDA(cudaHostAlloc((void**)&d.received[gpu],product(d.count,sizeof(double)),cudaHostAllocPortable));
    }
    return d;
}

void dump_layer(Dump& d, std::vector<Slab>& slabs, const Params& p,
                const std::vector<double>& X, const std::vector<double>& Y,
                const std::vector<double>& Z, int n, bool initial=false) {
    if (n%d.every) return;
    for (size_t gpu=0; gpu<slabs.size(); gpu++) {
        Slab& s=slabs[gpu]; CUDA(cudaSetDevice(s.device));
        sample_frame<<<(unsigned)((d.count+255)/256),256,0,s.stream>>>
            (initial ? s.prev : s.cur,s.grid,d.points,d.stride,d.count,d.device[gpu]);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpyAsync(d.received[gpu],d.device[gpu],product(d.count,sizeof(double)),
                             cudaMemcpyDeviceToHost,s.stream));
    }
    synchronize(slabs);
    const double ct=cos(p.at*n*p.tau);
    size_t m=0;
    for (int i=0; i<d.points; i++)
        for (int j=0; j<d.points; j++)
            for (int k=0; k<d.points; k++,m++) {
                // Не складываем частичные поля: прямой выбор владельца сохраняет
                // исходный double, в том числе знак нуля.
                const double value=d.received[d.owners[j]][m];
                const double error=value-X[i*d.stride]*Y[j*d.stride]*Z[k*d.stride]*ct;
                if (!std::isfinite(value) || !std::isfinite(error)) output_error("nonfinite visualization frame");
                d.values[m]=(float)value; d.errors[m]=(float)error;
            }
    // GPU streams are complete before this interval; no GPU work overlaps file IO.
    const double io_start=monotonic_seconds();
    if (fwrite(d.values.data(),sizeof(float),d.count,d.fu)!=d.count ||
        fwrite(d.errors.data(),sizeof(float),d.count,d.ferr)!=d.count)
        output_error("cannot write visualization frame");
    if (fflush(d.fu) || fflush(d.ferr)) output_error("cannot flush visualization frame");
    d.io_seconds+=monotonic_seconds()-io_start;
    d.layers.push_back(n);
}

void finish_dump(Dump& d, const Params& p, const std::vector<Slab>& slabs,
                 const std::string& out, const char* transport, int block_threads) {
    const double io_start=monotonic_seconds();
    const int close_u=fclose(d.fu), close_err=fclose(d.ferr);
    if (close_u || close_err) output_error("cannot close visualization files");
    FILE* header=fopen((out+".txt").c_str(),"w");
    if (!header) output_error("cannot open visualization header");
    fprintf(header,"prog=cuda_vis_timed\ngpus=%d\nblock_threads=%d\ntransport=%s\n",
            (int)slabs.size(),block_threads,transport);
    fprintf(header,"N=%d\nstride=%d\nP=%d\nLx=%.17g\nLy=%.17g\nLz=%.17g\nT=%.17g\nK=%d\ntau=%.17g\nat=%.17g\n",
            p.N,d.stride,d.points,p.Lx,p.Ly,p.Lz,p.T,p.K,p.tau,p.at);
    fprintf(header,"frames=%zu\nlayers=",d.layers.size());
    for (size_t m=0; m<d.layers.size(); m++)
        fprintf(header,"%d%s",d.layers[m],m+1<d.layers.size() ? " " : "\n");
    const bool failed=ferror(header);
    if (fclose(header) || failed) output_error("cannot write visualization header");
    d.io_seconds+=monotonic_seconds()-io_start;
}

void free_dump(Dump& d, const std::vector<Slab>& slabs) {
    for (size_t gpu=0; gpu<slabs.size(); gpu++) {
        CUDA(cudaSetDevice(slabs[gpu].device)); CUDA(cudaFree(d.device[gpu])); CUDA(cudaFreeHost(d.received[gpu]));
    }
}

int integer(const char* text) {
    char* end;
    errno = 0;
    const long n = strtol(text,&end,10);
    if (errno || *end || end==text || n<1 || n>INT_MAX-2) {
        fprintf(stderr,"error: invalid positive integer: %s\n",text); exit(1);
    }
    return (int)n;
}
double length(const char* text) { return strcmp(text,"pi")==0 ? PI : atof(text); }

int main(int argc, char** argv) {
    if (argc!=10 && argc!=11) {
        fprintf(stderr,"usage: %s N Lx Ly Lz T K out every stride [gpus=1|2]\n",argv[0]); return 1;
    }
    Params p;
    p.N=integer(argv[1]); p.Lx=length(argv[2]); p.Ly=length(argv[3]); p.Lz=length(argv[4]);
    p.T=atof(argv[5]); p.K=integer(argv[6]);
    const std::string out=argv[7];
    const int every=integer(argv[8]), stride=integer(argv[9]);
    const int gpus = argc==11 ? integer(argv[10]) : 1;
    if (out.empty() || p.N%stride!=0) {
        fprintf(stderr,"error: need nonempty output prefix and N divisible by stride\n"); return 1;
    }
    const size_t points=(size_t)p.N/stride+1;
    const size_t sample_count=product(product(points,points),points);
    const size_t sample_bytes=product(sample_count,sizeof(double));
    const char* block_env = getenv("CUDA_BLOCK_THREADS");
    const int block_threads = block_env ? integer(block_env) : 256;
    if (p.N<2 || p.K<2 || gpus>2 || p.Lx<=0 || p.Ly<=0 || p.Lz<=0 || p.T<=0 ||
        !std::isfinite(p.Lx) || !std::isfinite(p.Ly) || !std::isfinite(p.Lz) || !std::isfinite(p.T) ||
        (block_threads!=128 && block_threads!=256 && block_threads!=512)) {
        fprintf(stderr,"error: need N,K>=2; finite positive lengths/T; 1 or 2 GPUs; 128/256/512 block threads\n"); return 1;
    }
    p.hx=p.Lx/p.N; p.hy=p.Ly/p.N; p.hz=p.Lz/p.N; p.tau=p.T/p.K;
    p.at=PI*sqrt(1/(p.Lx*p.Lx)+4/(p.Ly*p.Ly)+9/(p.Lz*p.Lz));
    const double tau_max=1/sqrt(1/(p.hx*p.hx)+1/(p.hy*p.hy)+1/(p.hz*p.hz));
    const double courant=p.tau/tau_max;
    if (!std::isfinite(courant) || courant>1) {
        fprintf(stderr,"error: unstable or invalid grid, courant=%g\n",courant); return 1;
    }
    int available;
    CUDA(cudaGetDeviceCount(&available));
    if (available<gpus) { fprintf(stderr,"error: requested %d GPUs, visible %d\n",gpus,available); return 1; }
    for (int d=0; d<gpus; d++) { CUDA(cudaSetDevice(d)); CUDA(cudaFree(0)); }
    bool peer=false;
    if (gpus==2) {
        int a,b;
        CUDA(cudaDeviceCanAccessPeer(&a,0,1)); CUDA(cudaDeviceCanAccessPeer(&b,1,0));
        peer=a && b;
        printf("CUDA_PEER access_0_to_1=%d access_1_to_0=%d\n",a,b);
        if (peer) for (int d=0; d<2; d++) { CUDA(cudaSetDevice(d)); CUDA(cudaDeviceEnablePeerAccess(1-d,0)); }
    }
    const char* transport = gpus==1 ? "local" : (peer ? "peer" : "pinned_host");
    // Отсекаем заведомо непомещающуюся задачу до выделения host-аналитики.
    for (int d=0; d<gpus; d++) {
        const int ny=p.N/gpus+(d<p.N%gpus);
        const size_t minimum=product(product(product((size_t)p.N+1,(size_t)ny+2),(size_t)p.N+1),24);
        size_t free_bytes,total_bytes;
        CUDA(cudaSetDevice(d)); CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
        if (minimum>free_bytes/100*85) {
            fprintf(stderr,"error: three layers exceed GPU %d memory budget\n",d); return 1;
        }
    }
    // Подготовка аналитики совпадает с CPU; передаётся один раз до таймера.
    std::vector<double> X(p.N+1),Y(p.N+1),Z(p.N+1);
    for (int i=0; i<=p.N; i++) {
        X[i]=sin(1*PI*i*p.hx/p.Lx); Y[i]=sin(2*PI*i*p.hy/p.Ly); Z[i]=sin(3*PI*i*p.hz/p.Lz);
    }
    std::vector<Slab> slabs(gpus);
    for (int d=0; d<gpus; d++) {
        Slab& s=slabs[d]; s.device=d;
        s.grid.N=p.N; s.grid.ny=p.N/gpus+(d<p.N%gpus); s.grid.sy=d*(p.N/gpus)+std::min(d,p.N%gpus);
        s.threads=dim3(32,block_threads==512 ? 8 : 4,block_threads==128 ? 1 : 2);
        s.blocks=dim3((p.N-2)/s.threads.x+1,(s.grid.ny-1)/s.threads.y+1,(p.N-2)/s.threads.z+1);
        s.elements=product(product((size_t)p.N+1,(size_t)s.grid.ny+2),(size_t)p.N+1);
        s.partial_count=product(product(s.blocks.x,s.blocks.y),s.blocks.z);
        s.face_count=product(p.N-1,p.N-1);
        const size_t small=(s.partial_count+255)/256;
        const size_t factor_bytes=product((size_t)p.N+1,sizeof(double));
        const size_t field_bytes=product(s.elements,sizeof(double));
        const size_t faces=gpus==2 ? product(s.face_count,4) : 0;
        const size_t scratch=s.partial_count+small+2+faces;
        const size_t bytes=product(field_bytes,3)+product(scratch,sizeof(double))+product(factor_bytes,3)+sample_bytes;
        CUDA(cudaSetDevice(d));
        cudaDeviceProp prop; size_t free_bytes,total_bytes;
        CUDA(cudaGetDeviceProperties(&prop,d)); CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
        if (bytes>free_bytes/100*85 || (sample_count+255)/256>(unsigned)prop.maxGridSize[0] || block_threads>prop.maxThreadsPerBlock ||
            s.blocks.x>(unsigned)prop.maxGridSize[0] || s.blocks.y>(unsigned)prop.maxGridSize[1] ||
            s.blocks.z>(unsigned)prop.maxGridSize[2]) {
            fprintf(stderr,"error: device %d grid/resources exceed limits: required=%zu free=%zu (85%% budget)\n",d,bytes,free_bytes); return 1;
        }
        printf("CUDA_MEMORY device=%d ny=%d sy=%d bytes=%zu free_bytes=%zu total_bytes=%zu transport=%s\n",
               d,s.grid.ny,s.grid.sy,bytes,free_bytes,total_bytes,transport);
        CUDA(cudaStreamCreate(&s.stream));
        CUDA(cudaMalloc((void**)&s.prev,field_bytes)); CUDA(cudaMalloc((void**)&s.cur,field_bytes)); CUDA(cudaMalloc((void**)&s.next,field_bytes));
        CUDA(cudaMemsetAsync(s.prev,0,field_bytes,s.stream)); CUDA(cudaMemsetAsync(s.cur,0,field_bytes,s.stream)); CUDA(cudaMemsetAsync(s.next,0,field_bytes,s.stream));
        CUDA(cudaMalloc((void**)&s.partial,product(s.partial_count,sizeof(double))));
        CUDA(cudaMalloc((void**)&s.reduced,product(small,sizeof(double))));
        CUDA(cudaMalloc((void**)&s.errors,2*sizeof(double))); CUDA(cudaMemsetAsync(s.errors,0,2*sizeof(double),s.stream));
        CUDA(cudaMalloc((void**)&s.a.X,factor_bytes)); CUDA(cudaMalloc((void**)&s.a.Y,factor_bytes)); CUDA(cudaMalloc((void**)&s.a.Z,factor_bytes));
        CUDA(cudaMemcpy(s.a.X,X.data(),factor_bytes,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(s.a.Y,Y.data(),factor_bytes,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(s.a.Z,Z.data(),factor_bytes,cudaMemcpyHostToDevice));
        if (gpus==2) {
            const size_t face_bytes=product(s.face_count,sizeof(double));
            CUDA(cudaMalloc((void**)&s.send_low,face_bytes)); CUDA(cudaMalloc((void**)&s.send_high,face_bytes));
            CUDA(cudaMalloc((void**)&s.recv_low,face_bytes)); CUDA(cudaMalloc((void**)&s.recv_high,face_bytes));
            if (!peer) {
                CUDA(cudaHostAlloc((void**)&s.host_low,face_bytes,cudaHostAllocPortable));
                CUDA(cudaHostAlloc((void**)&s.host_high,face_bytes,cudaHostAllocPortable));
            }
        }
    }
    Dump dump=make_dump(p,slabs,out,every,stride);
    synchronize(slabs);
    struct timespec start,end;
    if (clock_gettime(CLOCK_MONOTONIC,&start)!=0) { perror("clock_gettime"); return 1; }
    for (int d=0; d<gpus; d++) {
        Slab& s=slabs[d]; CUDA(cudaSetDevice(d));
        init_u0<<<s.blocks,s.threads,0,s.stream>>>(s.prev,s.grid,s.a); CUDA(cudaGetLastError());
    }
    exchange(slabs,true,peer);
    for (int d=0; d<gpus; d++) {
        Slab& s=slabs[d]; CUDA(cudaSetDevice(d));
        init_u1<<<s.blocks,s.threads,0,s.stream>>>(s.cur,s.prev,p,s.grid); CUDA(cudaGetLastError());
        max_error(s,p,0,s.prev); max_error(s,p,p.tau,s.cur);
    }
    dump_layer(dump,slabs,p,X,Y,Z,0,true);
    dump_layer(dump,slabs,p,X,Y,Z,1);
    for (int n=1; n<p.K; n++) {
        exchange(slabs,false,peer);
        for (int d=0; d<gpus; d++) {
            Slab& s=slabs[d]; CUDA(cudaSetDevice(d));
            step<<<s.blocks,s.threads,0,s.stream>>>(s.next,s.cur,s.prev,p,s.grid); CUDA(cudaGetLastError());
            std::swap(s.prev,s.cur); std::swap(s.cur,s.next);
            max_error(s,p,(n+1)*p.tau,s.cur);
        }
        dump_layer(dump,slabs,p,X,Y,Z,n+1);
    }
    synchronize(slabs);
    double err_max=0,err_final=0;
    for (int d=0; d<gpus; d++) {
        double errors[2]; CUDA(cudaSetDevice(d));
        CUDA(cudaMemcpy(errors,slabs[d].errors,sizeof(errors),cudaMemcpyDeviceToHost));
        if (!std::isfinite(errors[0]) || !std::isfinite(errors[1])) {
            fprintf(stderr,"error: nonfinite solution/error on GPU %d\n",d); return 1;
        }
        err_max=std::max(err_max,errors[0]); err_final=std::max(err_final,errors[1]);
    }
    finish_dump(dump,p,slabs,out,transport,block_threads);
    if (clock_gettime(CLOCK_MONOTONIC,&end)!=0) { perror("clock_gettime"); return 1; }
    const double time_total=(end.tv_sec-start.tv_sec)+(end.tv_nsec-start.tv_nsec)*1e-9;
    const double time_io=dump.io_seconds;
    const double time=time_total-time_io;
    if (!std::isfinite(time) || time<0 || time_io<0) output_error("invalid timing accounting");
    free_dump(dump,slabs);
    printf("RESULT prog=cuda_vis_timed procs=1 threads=1 gpus=%d N=%d Lx=%.6f Ly=%.6f Lz=%.6f T=%g K=%d tau=%g "
           "courant=%.3f block_threads=%d transport=%s time=%.9f time_total=%.9f time_io=%.9f frames=%zu every=%d stride=%d err_max=%.6e err_final=%.6e\n",
           gpus,p.N,p.Lx,p.Ly,p.Lz,p.T,p.K,p.tau,courant,block_threads,transport,time,time_total,time_io,dump.layers.size(),every,stride,err_max,err_final);
    for (int d=0; d<gpus; d++) {
        Slab& s=slabs[d]; CUDA(cudaSetDevice(d));
        CUDA(cudaFree(s.prev)); CUDA(cudaFree(s.cur)); CUDA(cudaFree(s.next));
        CUDA(cudaFree(s.partial)); CUDA(cudaFree(s.reduced)); CUDA(cudaFree(s.errors));
        CUDA(cudaFree(s.a.X)); CUDA(cudaFree(s.a.Y)); CUDA(cudaFree(s.a.Z));
        if (gpus==2) {
            CUDA(cudaFree(s.send_low)); CUDA(cudaFree(s.send_high)); CUDA(cudaFree(s.recv_low)); CUDA(cudaFree(s.recv_high));
            if (!peer) { CUDA(cudaFreeHost(s.host_low)); CUDA(cudaFreeHost(s.host_high)); }
        }
        CUDA(cudaStreamDestroy(s.stream));
        if (peer) CUDA(cudaDeviceDisablePeerAccess(1-d));
    }
    return 0;
}
