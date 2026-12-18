#!/usr/bin/env python3
"""Local audit: new transfer-inclusive CUDA timings versus Polus hybrid/MPI."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import argparse,csv,hashlib,json,math,statistics,re

ROOT=Path(__file__).resolve().parents[2]
def table(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def result(p):
 lines=[s for s in p.read_text().splitlines() if s.startswith('RESULT ')]
 if len(lines)!=1:raise ValueError('expected exactly one RESULT: '+str(p))
 return dict(t.split('=',1) for t in lines[0].split()[1:])
def checksums(batch,path,kind):
 seen=set()
 for line in path.read_text().splitlines():
  digest,original=line.split(None,1);name=Path(original).name
  if kind=='build':p=batch/('bin' if '/bin/' in original else 'src')/name
  elif kind=='fields':p=batch/'fields'/name
  else:p=batch/name
  if name in seen:raise ValueError('duplicate checksum: '+name)
  seen.add(name)
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('checksum mismatch: '+str(p))
 return seen

def collect(batch,baseline,main):
 series=dict(s.split('\t',1) for s in (batch/'series.tsv').read_text().splitlines())
 scope=series['scope'];assert scope in {'node_transfer_timing','cuda_mpi_tuning'}
 expected=90 if scope=='node_transfer_timing' else 20
 rows=table(batch/'experiments.tsv');assert len(rows)==expected==int(series['expected_cases']) and series['repeats']=='5'
 assert len({r['case_id'] for r in rows})==expected
 assert checksums(batch,batch/'metadata/rebench_scripts.sha256','scripts')=={'config.sh','rebench_config.sh','submit.sh','job.sh','affinity.sh','cpu_topology.sh','requested_slots.awk','series.tsv','experiments.tsv'}
 checksums(batch,batch/'metadata/sha256.txt','build')
 assert (batch/'metadata/manifest.sha256').read_text().split()[0]==hashlib.sha256((batch/'experiments.tsv').read_bytes()).hexdigest()
 got={(r['prog'],int(r['N']),r['L'],int(r['procs']),int(r['threads']),int(r['gpus']),int(r['block']),int(r['repeat'])) for r in rows}
 if scope=='node_transfer_timing':
  wanted={(mode,n,l,p,t,g,b,r) for n in [128,256,512] for l in ['1','pi'] for r in range(1,6) for mode,p,t,g,b in [('mpi_omp',5,4,0,0),('cuda_vis_timed',1,1,1,256),('cuda_vis_timed',1,1,2,256)]}
 else:
  assert len({(r['N'],r['L']) for r in rows})==1
  n=int(rows[0]['N']);l=rows[0]['L']
  wanted={('cuda_mpi_timed',n,l,g,1,g,b,r) for g,b in [(1,256),(2,128),(2,256),(2,512)] for r in range(1,6)}
 assert got==wanted and all(r['kind']=='timing' and r['T']=='0.02' and r['K']=='40' for r in rows)
 jobs_list=table(batch/'jobs.tsv');jobs={r['case_id']:r['job_id'] for r in jobs_list}
 assert len(jobs)==len(jobs_list) and len(set(jobs.values()))==len(jobs) and not set(jobs)-{r['case_id'] for r in rows}
 records=[];statuses=[];conditions=set()
 for row in rows:
  case=row['case_id'];job=jobs.get(case,'')
  try:
   assert job and (batch/'status'/(case+'.done')).read_text().strip()==job and not (batch/'status'/(case+'.failed')).exists()
   assert (batch/'logs'/(case+'.'+job+'.err')).stat().st_size==0
   assert 'Successfully completed.' in (batch/'logs'/(case+'.'+job+'.out')).read_text()
   meta=(batch/'metadata'/(case+'.'+job+'.txt')).read_text()
   m=dict(s.split('=',1) for s in meta.splitlines() if '=' in s)
   assert m['job_id']==job and m['case_id']==case and m['slots']=='20' and m['online_cores']=='20' and m['online_sockets']=='2'
   assert m['LSB_JOB_SMT_MODE']=='unset'
   uuids=tuple(re.findall(r'UUID:\s*(GPU-[^)\s]+)',meta));assert len(uuids)==2 and len(set(uuids))==2
   conditions.add((m['host'],uuids))
   raw=batch/'raw'/(case+'.'+job+'.txt');v=result(raw)
   assert v==result(batch/'data'/(case+'.txt'))
   for key in ['prog','N','procs','threads','K']:assert v[key]==row[key]
   length=math.pi if row['L']=='pi' else 1
   assert all(abs(float(v[k])-length)<=0.00000051 for k in ['Lx','Ly','Lz']) and float(v['T'])==.02
   assert all(math.isfinite(float(v[k])) and float(v[k])>=0 for k in ['time','err_max','err_final'])
   mode=row['prog'];rec=dict(case=case,job=job,L=row['L'],N=int(row['N']),prog=mode,procs=int(row['procs']),threads=int(row['threads']),gpus=int(row['gpus']),block=int(row['block']),repeat=int(row['repeat']),time=v['time'],time_total=v.get('time_total',''),time_io=v.get('time_io',''),err_max=v['err_max'],err_final=v['err_final'])
   if mode!='cuda_vis_timed':
    prefix=batch/'metadata'/(case+'.'+job)
    assert Path(str(prefix)+'.affinity.err').stat().st_size==0 and 'AFFINITY_OK ' in Path(str(prefix)+'.affinity.txt').read_text()
    topology={int(line.split(',')[0]):tuple(line.split(',')[1:]) for line in Path(str(prefix)+'.cpu_topology.csv').read_text().splitlines()}
    for phase in ['probe','app']:
     assigned=[]
     rankfiles=list((batch/'metadata').glob(case+'.'+job+'.'+phase+'.rank*.txt'));assert len(rankfiles)==int(row['procs'])
     for rankfile in rankfiles:
      rankmeta=dict(s.split('=',1) for s in rankfile.read_text().splitlines() if '=' in s)
      cpus=list(map(int,rankmeta['selected_physical_cpus'].split()));assert len(cpus)==int(row['threads'])
      assigned.extend(topology[c] for c in cpus)
     assert len(set(assigned))==len(assigned)==int(row['procs'])*int(row['threads'])
   if mode!='mpi_omp':
    assert v['gpus']==row['gpus'] and v['block_threads']==row['block'] and v['every']=='2' and v['stride']=='4' and v['frames']=='21'
    total,io,t=map(Decimal,[v['time_total'],v['time_io'],v['time']]);assert 0<=io<=total and abs(total-io-t)<=Decimal('0.000000003')
    memories=[dict(s.split('=',1) for s in line.split()[1:]) for line in raw.read_text().splitlines() if line.startswith('CUDA_MEMORY ')]
    assert len(memories)==int(row['gpus']) and all(0<int(m['bytes'])*100<=int(m['free_bytes'])*85 for m in memories)
    if mode=='cuda_mpi_timed':
     maps=[dict(s.split('=',1) for s in line.split()[1:]) for line in raw.read_text().splitlines() if line.startswith('CUDA_MAP ')]
     assert {int(m['rank']) for m in maps}==set(range(int(row['gpus']))) and len({m['pci_bus'] for m in maps})==int(row['gpus'])
    h=dict(line.split('=',1) for line in (batch/'fields'/(case+'.txt')).read_text().splitlines())
    assert h['prog']==mode and h['gpus']==row['gpus'] and h['N']==row['N'] and h['frames']=='21' and h['stride']=='4' and h['layers']==' '.join(map(str,range(0,41,2)))
    for key in ['Lx','Ly','Lz']:assert float(h[key])==length
    if row['repeat']=='1':
     assert checksums(batch,batch/'metadata'/(case+'.'+job+'.fields.sha256'),'fields')=={case+'.txt',case+'_u.bin',case+'_err.bin'}
     import numpy as np
     shape=(21,int(row['N'])//4+1,int(row['N'])//4+1,int(row['N'])//4+1)
     for suffix in ['u','err']:
      a=np.fromfile(batch/'fields'/(case+'_'+suffix+'.bin'),np.float32)
      assert a.size==math.prod(shape) and np.isfinite(a).all()
      if suffix=='u':
       a=a.reshape(shape);assert not np.any(a[:,[0,-1],:,:]) and not np.any(a[:,:,:,[0,-1]]) and np.array_equal(a[:,:,0,:],a[:,:,-1,:])
   records.append(rec);status='OK'
  except (AssertionError,OSError,ValueError,KeyError) as exc:status=type(exc).__name__+': '+str(exc)
  statuses.append(dict(case=case,job=job,status=status))
 write(batch/'rebench_status.tsv',statuses)
 if len(records)!=expected or len(conditions)!=1:raise ValueError('incomplete/invalid series or mixed node/GPU identities; see rebench_status.tsv')
 groups=defaultdict(list)
 for rec in records:groups[tuple(rec[k] for k in ['L','N','prog','procs','threads','gpus','block'])].append(rec)
 averages=[]
 for key,group in groups.items():
  assert len(group)==5 and {r['repeat'] for r in group}==set(range(1,6))
  for error in ['err_max','err_final']:assert len({r[error] for r in group})==1
  t=[Decimal(r['time']) for r in group];mean=sum(t)/5
  avg=dict(zip(['L','N','prog','procs','threads','gpus','block'],key));avg.update(runs=5,time_mean=str(mean),time_min=str(min(t)),time_max=str(max(t)),stdev=statistics.stdev(map(float,t)),err_max=group[0]['err_max'],err_final=group[0]['err_final'])
  avg.update(time_total_mean=str(sum(Decimal(r['time_total']) for r in group)/5) if group[0]['time_total'] else '',time_io_mean=str(sum(Decimal(r['time_io']) for r in group)/5) if group[0]['time_io'] else '')
  averages.append(avg)
 write(batch/'timing_runs.tsv',records);write(batch/'timing_avg.tsv',averages)
 comparisons=[]
 if scope=='node_transfer_timing':
  mpi_comparisons=[];cuda_mpi_comparisons=[];baseline_provenance=[]
  old_manifest=table(baseline/'experiments.tsv');old_jobs={r['case_id']:r['job_id'] for r in table(baseline/'jobs.tsv')}

  for L in ['1','pi']:
   for N in [128,256,512]:
    hybrid=next(r for r in averages if r['L']==L and r['N']==N and r['prog']=='mpi_omp')
    for g in [1,2]:
     cuda=next(r for r in averages if r['L']==L and r['N']==N and r['gpus']==g)
     assert (cuda['err_max'],cuda['err_final'])==(hybrid['err_max'],hybrid['err_final'])
     c,h=Decimal(cuda['time_mean']),Decimal(hybrid['time_mean'])
     comparisons.append(dict(L=L,N=N,gpus=g,cuda_mean=str(c),hybrid_mean=str(h),cuda_minus_hybrid_seconds=str(c-h),hybrid_over_cuda_speedup=str(h/c)))
    old_cases=[r for r in old_manifest if r['prog']=='mpi' and int(r['N'])==N and r['L']==L]
    assert len(old_cases)==5 and {int(r['repeat']) for r in old_cases}==set(range(1,6))
    old_times=[]
    for old in old_cases:
     assert old['procs']=='20' and old['threads']=='1' and old['T']=='0.02' and old['K']=='40'
     oc=old['case_id'];oj=old_jobs[oc];raw=baseline/'raw'/(oc+'.'+oj+'.txt')
     assert (baseline/'status'/(oc+'.done')).read_text().strip()==oj
     assert 'Successfully completed.' in (baseline/'logs'/(oc+'.'+oj+'.out')).read_text()
     assert (baseline/'logs'/(oc+'.'+oj+'.err')).stat().st_size==0
     om=dict(line.split('=',1) for line in (baseline/'metadata'/(oc+'.'+oj+'.txt')).read_text().splitlines() if '=' in line)
     assert om['host']==next(iter(conditions))[0]
     ov=result(raw);assert ov==result(baseline/'data'/(oc+'.txt'))
     assert ov['procs']=='20' and ov['threads']=='1' and ov['K']=='40' and float(ov['T'])==.02
     assert (ov['err_max'],ov['err_final'])==(hybrid['err_max'],hybrid['err_final'])
     old_times.append(Decimal(ov['time']))
     baseline_provenance.append(dict(path=str(raw.resolve()),sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    mpi=sum(old_times)/5;h=Decimal(hybrid['time_mean'])
    mpi_comparisons.append(dict(L=L,N=N,mpi20_mean=str(mpi),hybrid5x4_mean=str(h),hybrid_minus_mpi_seconds=str(h-mpi),mpi_over_hybrid_speedup=str(mpi/h),baseline=str(baseline),note='same Polus node and parameters; different dates'))
    for g in [1,2]:
     cuda=next(r for r in averages if r['L']==L and r['N']==N and r['gpus']==g);c=Decimal(cuda['time_mean'])
     cuda_mpi_comparisons.append(dict(L=L,N=N,gpus=g,cuda_mean=str(c),mpi20_mean=str(mpi),cuda_minus_mpi_seconds=str(c-mpi),mpi_over_cuda_speedup=str(mpi/c)))
  write(batch/'mpi_hybrid_comparison.tsv',mpi_comparisons)
  write(batch/'cuda_mpi20_comparison.tsv',cuda_mpi_comparisons)
  (batch/'baseline_provenance.json').write_text(json.dumps(baseline_provenance,indent=2)+'\n')
  write(batch/'cuda_hybrid_comparison.tsv',comparisons)
 else:
  if main:
   primary=table(main/'timing_avg.tsv')
   for r in averages:
    ordinary=next(a for a in primary if a['prog']=='cuda_vis_timed' and a['L']==r['L'] and int(a['N'])==r['N'] and int(a['gpus'])==r['gpus'])
    assert (ordinary['err_max'],ordinary['err_final'])==(r['err_max'],r['err_final'])
    a,b=Decimal(ordinary['time_mean']),Decimal(r['time_mean'])
    comparisons.append(dict(L=r['L'],N=r['N'],gpus=r['gpus'],block=r['block'],cuda_mpi_mean=str(b),cuda_one_process_mean=str(a),mpi_minus_one_process_seconds=str(b-a),one_process_over_mpi_speedup=str(a/b)))
   write(batch/'mpi_cuda_comparison.tsv',comparisons)
  best=min((r for r in averages if r['gpus']==2),key=lambda r:Decimal(r['time_mean']))
  (batch/'selected_block.json').write_text(json.dumps(dict(block=best['block'],mean=best['time_mean'],selection='minimum of five-run means among tested 128/256/512, not a global optimum'),indent=2)+'\n')
 print('Verified',len(records),'runs;',len(averages),'five-run averages; comparisons:',len(comparisons))

def main():
 p=argparse.ArgumentParser();p.add_argument('batch',type=Path);p.add_argument('--baseline',type=Path,default=ROOT/'results/polus_comparison_review_20261211/polus_comparison_20261211_031308_4wLuou');p.add_argument('--main',type=Path)
 a=p.parse_args()
 try:collect(a.batch.resolve(),a.baseline,a.main)
 except (AssertionError,OSError,ValueError,KeyError,StopIteration) as exc:
  from datetime import datetime
  stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
  for name in ['timing_runs.tsv','timing_avg.tsv','cuda_hybrid_comparison.tsv','mpi_hybrid_comparison.tsv','cuda_mpi20_comparison.tsv','mpi_cuda_comparison.tsv','selected_block.json']:
   f=a.batch/name
   if f.exists():f.rename(f.with_name(f.name+'.invalid_'+stamp))
  print('error:',type(exc).__name__,str(exc));return 1
 return 0
if __name__=='__main__':raise SystemExit(main())
