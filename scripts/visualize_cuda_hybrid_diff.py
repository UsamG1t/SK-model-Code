#!/usr/bin/env python3
"""Compare matching saved CUDA/MPI+OpenMP fields; render signed differences."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
ROOT=Path(__file__).resolve().parents[1]
def header(p):return dict(s.split('=',1) for s in p.read_text().splitlines())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_case(L):
 cuda=ROOT/'results/polus_cuda_visualization_review_20261211/polus_cuda_vis_20261211_114521_wxJrU3/data'/f'cuda_vis_G1_L{L}'
 hybrid=ROOT/'data'/('vis_mpi_omp_1_1_1' if L=='1' else 'vis_mpi_omp_pi_pi_pi')
 h=header(cuda.with_suffix('.txt'));other=header(hybrid.with_suffix('.txt'))
 for key in ['N','stride','P','Lx','Ly','Lz','T','K','tau','at','frames','layers']:
  if h[key]!=other[key]:raise ValueError('Incompatible field parameter: '+key)
 shape=(int(h['frames']),)+(int(h['P']),)*3
 p=Path(str(cuda)+'_u.bin');q=Path(str(hybrid)+'_u.bin')
 a=np.fromfile(p,np.float32).reshape(shape);b=np.fromfile(q,np.float32).reshape(shape)
 if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Nonfinite input')
 delta=a.astype(np.float64)-b.astype(np.float64)
 second=Path(str(cuda).replace('_G1_','_G2_')+'_u.bin')
 if digest(second)!=digest(p):raise ValueError('GPU1/GPU2 fields differ; select separately')
 info=dict(L=L,N=int(h['N']),K=int(h['K']),frames=shape[0],source_precision='float32 snapshots; subtraction in float64',cuda_source=str(p.relative_to(ROOT)),hybrid_source=str(q.relative_to(ROOT)),cuda_sha256=digest(p),hybrid_sha256=digest(q),gpu1_gpu2_bytes_equal=True,hybrid_procs=int(other['procs']),hybrid_threads=int(other['threads']),max_abs=float(abs(delta).max()),rms=float(np.sqrt(np.mean(delta**2))),nonzero_values=int(np.count_nonzero(delta)),values=int(delta.size))
 return h,delta,info

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--L',choices=['1','pi'],required=True);args=parser.parse_args()
 h,delta,info=load_case(args.L)
 # Common fixed range across both domains, chosen from actual differences.
 _,other,_=load_case('pi' if args.L=='1' else '1')
 vmax=max(float(np.abs(delta).max()),float(np.abs(other).max()));del other
 out=ROOT/'results/cuda_hybrid_diff_20261217';out.mkdir(exist_ok=True)
 np.save(out/f'difference_L{args.L}.npy',delta)
 points=int(h['P']);length=float(h['Lx']);coords=np.linspace(0,length,points)
 x,y,z=np.meshgrid(coords,coords,coords,indexing='ij')
 mask=np.any(delta!=0,axis=0);xx,yy,zz=x[mask],y[mask],z[mask];samples=delta[:,mask]
 plane=int(np.argmax(np.max(np.abs(delta),axis=(0,1,3))))
 scale=vmax if vmax else 1.;norm=plt.Normalize(-scale,scale);cmap=plt.get_cmap('coolwarm')
 fig=plt.figure(figsize=(10,4.6),dpi=100);ax=fig.add_subplot(121,projection='3d');sliceax=fig.add_subplot(122)
 fig.subplots_adjust(top=.77,wspace=.3,right=.88,bottom=.15)
 barax=fig.add_axes([.91,.2,.018,.49]);fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=barax,label='signed difference (absolute units)')
 image=sliceax.imshow(delta[0,:,plane,:].T,origin='lower',extent=[0,length,0,length],norm=norm,cmap=cmap,interpolation='nearest',aspect='equal')
 sliceax.set(xlabel='x',ylabel='z',title=f'y = {coords[plane]:.4g} (largest-residual plane)')
 layers=list(map(int,h['layers'].split()));tau=float(h['tau'])
 def draw(m):
  ax.clear();values=samples[m];colors=cmap(norm(values));colors[:,3]=np.minimum(np.abs(values)/scale,1)
  ax.scatter(xx,yy,zz,c=colors,s=8,depthshade=False,edgecolors='none')
  ax.set(xlim=(0,length),ylim=(0,length),zlim=(0,length),xlabel='x',ylabel='y',zlabel='z',title='3D: nodes with nonzero residual')
  ax.view_init(elev=25,azim=-60+90*m/len(delta))
  image.set_data(delta[m,:,plane,:].T)
  fig.suptitle(f'CUDA (Polus, 1/2 GPUs) - MPI+OpenMP (local, 2 x 4)\nL={args.L}; t={layers[m]*tau:.4f}; max |difference|={np.abs(delta[m]).max():.3e}\nStored float32 fields; fixed amplified color scale',fontsize=11)
  return image,
 dest=ROOT/'data'/f'diff_cuda_mpi_omp_L{args.L}_20261217.gif'
 FuncAnimation(fig,draw,frames=len(delta),cache_frame_data=False).save(dest,writer=PillowWriter(fps=20))
 plt.close(fig);info.update(gif=str(dest.relative_to(ROOT)),color_vmax=vmax,slice_j=plane,slice_y=float(coords[plane]),fps=20)
 (out/f'analysis_L{args.L}.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)
if __name__=='__main__':main()
