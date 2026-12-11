# Portable CSV validation; no Python dependency on Polus.
# awk -v kind=metrics|trace|telemetry -v expected_gpus=1|2 -f THIS FILE
function trim(s) {sub(/^[ \t]+/,"",s);sub(/[ \t\r]+$/,"",s);return s}
function csv(line, a,    i,c,q,n,s) {
    for(i in a)delete a[i]
    n=1;s="";q=0
    for(i=1;i<=length(line);i++) {
        c=substr(line,i,1)
        if(c=="\"") {
            if(q && substr(line,i+1,1)=="\""){s=s "\"";i++}else q=!q
        }else if(c=="," && !q){a[n++]=trim(s);s=""}else s=s c
    }
    a[n]=trim(s);return n
}
function numeric(s) {return trim(s) ~ /^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?([ \t]*(%|[kKMGT]?B\/s|ns|us|ms|s|MiB))?$/}
function metric_ok(name,s,    v) {
    if(!numeric(s))return 0
    v=s+0
    if(name=="achieved_occupancy") {if(s~/%$/)v/=100;return v>0 && v<=1}
    return v>0 && s!~/%$/
}
BEGIN {
    split("achieved_occupancy dram_read_throughput dram_write_throughput",metrics," ")
    if(expected_gpus!=1 && expected_gpus!=2) {bad=1;exit 1}
}
{
    n=csv($0,f)
    if(f[1]=="Device" || f[1]=="Start" || f[1]=="timestamp") {
        for(k in h)delete h[k]
        for(i=1;i<=n;i++)h[f[i]]=i
        next
    }
    if(kind=="telemetry" && ("index" in h)) {
        d=f[h["index"]];u=f[h["utilization.gpu [%]"]];m=f[h["memory.used [MiB]"]]
        if(d~/^[0-9]+$/ && d<expected_gpus && numeric(u) && u+0<=100 && numeric(m)) {
            samples[d]++;if(u+0>0 && m+0>1000)active[d]++
        }
    }
    if(kind=="trace" && ("Grid X" in h) && ("Device" in h)) {
        name=f[h["Name"]];d=f[h["Device"]]
        if(index(name,"step(") && d!="") {
            if(numeric(f[h["Start"]]) && numeric(f[h["Duration"]]) && f[h["Duration"]]+0>0)steps[d]++
            else bad=1
        }
        if(index(name,"error_partial(") && d!="" && numeric(f[h["Duration"]]) && f[h["Duration"]]+0>0)errors[d]++
    }
    if(kind=="metrics" && ("Device" in h)) {
        d=f[h["Device"]];kernel=f[h["Kernel"]]
        if(!index(kernel,"step(") || d=="")next
        if("Metric Name" in h) {
            name=f[h["Metric Name"]]
            for(i=1;i<=3;i++)if(name==metrics[i]) {
                values_ok=("Avg" in h) && metric_ok(name,f[h["Avg"]])
                if(("Min" in h) && !metric_ok(name,f[h["Min"]]))values_ok=0
                if(("Max" in h) && !metric_ok(name,f[h["Max"]]))values_ok=0
                if(values_ok)good[d SUBSEP name]=1
                else bad=1
            }
        }else for(i=1;i<=3;i++) {
            name=metrics[i]
            if((name in h) && metric_ok(name,f[h[name]]))good[d SUBSEP name]=1
            else bad=1
        }
        devices[d]=1
    }
}
END {
    count=0
    if(kind=="metrics") {
        for(d in devices) {
            complete=1;for(i=1;i<=3;i++)if(!((d SUBSEP metrics[i]) in good))complete=0
            if(complete)count++
        }
    }else if(kind=="trace") {for(d in steps)if(steps[d]>0 && errors[d]>0)count++}
    else if(kind=="telemetry") {for(d in samples)if(samples[d]>=2 && active[d]>0)count++}
    else bad=1
    ok=!bad && count==expected_gpus
    printf "%s kind=%s validated_devices=%d expected_devices=%d\n",ok?"VALID":"INVALID",kind,count,expected_gpus
    exit !ok
}
