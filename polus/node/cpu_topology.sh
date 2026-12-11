#!/bin/bash
# Online topology intersected with the current process/rank's allowed mask.
# Sourced by job.sh and affinity.sh; never enables offline CPUs.
node_cpu_topology() {
    ALLOWED=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    [[ -n "$ALLOWED" ]] || { echo 'error: CPU allowed mask missing' >&2; return 1; }
    NODE_CPU_TOPOLOGY=$(LC_ALL=C lscpu -b -p=CPU,CORE,SOCKET | awk -F, -v allowed="$ALLOWED" '
      BEGIN {
        n=split(allowed,parts,",")
        for(i=1;i<=n;i++) {
          m=split(parts[i],range,"-"); last=(m==2 ? range[2] : range[1])
          for(cpu=range[1]+0;cpu<=last;cpu++)ok[cpu]=1
        }
      }
      !/^#/ && ($1 in ok) {
        if(NF!=3 || $1!~/^[0-9]+$/ || $2!~/^[0-9]+$/ || $3!~/^[0-9]+$/ || seen[$1]++)bad=1
        print
      }
      END {if(bad)exit 1}') || return 1
    [[ -n "$NODE_CPU_TOPOLOGY" ]] || { echo 'error: no allowed online CPUs' >&2; return 1; }
    read -r -a CPUS <<< "$(printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '{printf "%s ",$1}')"
    NODE_CORES=$(printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '!seen[$2","$3]++{n++} END{print n+0}')
    NODE_SOCKETS=$(printf '%s\n' "$NODE_CPU_TOPOLOGY" | awk -F, '!seen[$3]++{n++} END{print n+0}')
    export NODE_ALLOWED_CPUS="${CPUS[*]}"
}
