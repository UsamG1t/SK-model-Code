// Проверка размещения отдельным процессом перед CPU-расчётом; не замер времени.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <omp.h>
#ifdef NODE_MPI
#include <mpi.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    int rank=0,procs=1;
#ifdef NODE_MPI
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&procs);
    if(provided<MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
#endif
    if(argc!=2) { fprintf(stderr,"usage: affinity_check threads\n"); exit(1); }
    const int expected=atoi(argv[1]);
    const char* text=getenv("NODE_ALLOWED_CPUS");
    if(expected<1 || expected>160 || !text) { fprintf(stderr,"error: affinity environment missing\n"); exit(1); }
    cpu_set_t allowed; CPU_ZERO(&allowed);
    while(*text) {
        if(*text==' ') {text++; continue;}
        char* end; const long n=strtol(text,&end,10);
        if(end==text || n<0 || n>=CPU_SETSIZE) {fprintf(stderr,"error: CPU list\n");exit(1);}
        CPU_SET((int)n,&allowed); text=end;
    }
    omp_set_dynamic(0);
    std::vector<int> cpus(expected,-1);
    int actual=0,bad=0;
    #pragma omp parallel
    {
        const int tid=omp_get_thread_num(); cpu_set_t mask;
        const int rc=sched_getaffinity(0,sizeof(mask),&mask);
        const int cpu=sched_getcpu();
        #pragma omp critical
        {
            actual=omp_get_num_threads();
            if(tid>=expected || rc || cpu<0 || cpu>=CPU_SETSIZE ||
               CPU_COUNT(&mask)!=1 || !CPU_ISSET(cpu,&allowed) || !CPU_ISSET(cpu,&mask)) bad=1;
            else cpus[tid]=cpu;
            printf("AFFINITY rank=%d thread=%d cpu=%d mask_count=%d\n",rank,tid,cpu,rc ? -1 : CPU_COUNT(&mask));
        }
    }
    if(actual!=expected) bad=1;
    std::vector<int> all(procs*expected);
#ifdef NODE_MPI
    MPI_Allgather(cpus.data(),expected,MPI_INT,all.data(),expected,MPI_INT,MPI_COMM_WORLD);
    int global; MPI_Allreduce(&bad,&global,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD); bad=global;
#else
    all=cpus;
#endif
    std::vector<int> seen(CPU_SETSIZE,0);
    for(size_t i=0;i<all.size();i++) {
        const int cpu=all[i];
        if(cpu<0 || cpu>=CPU_SETSIZE || seen[cpu]++) bad=1;
    }
    if(rank==0 && !bad) printf("AFFINITY_OK ranks=%d threads=%d unique_cpus=%d\n",procs,expected,procs*expected);
    if(bad) fprintf(stderr,"error: unexpected CPU affinity/team size\n");
#ifdef NODE_MPI
    MPI_Finalize();
#endif
    return bad ? 1 : 0;
}
