"""Independent reference: 1xN hinged floats, PyChrono + MoorDyn, simplified hydro.
Hydro = hydrostatic pressure under the local wave surface + damping. NO added mass/radiation/diffraction."""
import sys,time,os,numpy as np, pychrono as ch, moordyn
mode=sys.argv[1]; N=int(sys.argv[2]); T=float(sys.argv[3]); dt=float(sys.argv[4]) if len(sys.argv)>4 else .01
rho,g=1000.,9.81; L=2.5; H=.5; m=500.; A=L*L; draft=m/(rho*A)
amp,Tw=(.15,4.) if mode=='wave' else (0,4.); U=0 if mode=='decay' else 20.
w=2*np.pi/Tw; k=w*w/g
Fw=.5*1.225*U**2*A*.3   # assumed net coefficient 0.3 on plan area
s=ch.ChSystemSMC(); s.SetGravitationalAcceleration(ch.ChVector3d(0,0,-g))
SV=os.environ.get("SV","QR"); sol=ch.ChSolverSparseQR() if SV=="QR" else ch.ChSolverSparseLU() if SV=="LU" else ch.ChSolverMINRES()
if SV=="MR": sol.SetMaxIterations(500); sol.SetTolerance(1e-8); sol.EnableDiagonalPreconditioner(True)
s.SetSolver(sol); s.SetTimestepperType(ch.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
z0=H/2-draft+(.02 if mode=='decay' else 0); B=[]; J=[]; acc=[]
for i in range(N):
    b=ch.ChBody(); b.SetMass(m); b.SetInertiaXX(ch.ChVector3d(m*(L*L+H*H)/12,m*(L*L+H*H)/12,m*2*L*L/12))
    b.SetPos(ch.ChVector3d((i+.5)*L,0,z0)); s.AddBody(b); B.append(b); acc.append(b.AddAccumulator())
    if i:
        l=ch.ChLinkLockRevolute(); l.Initialize(B[i-1],b,ch.ChFramed(ch.ChVector3d(i*L,0,z0),ch.QuatFromAngleX(np.pi/2))); s.AddLink(l); J.append(l)
c=(np.arange(5)+.5)/5*L-L/2; cx,cy=[a.ravel() for a in np.meshgrid(c,c)]
cell=np.stack([cx,cy,np.full(25,-H/2)],1); dA=A/25; cz=1500./25; cxd=400./25
moor=mode!='decay'
if moor:
    X=N*L; ax=30; pts=[(1,'Fixed',-ax,15,-10),(2,'Fixed',-ax,-15,-10),(3,'Fixed',X+ax,15,-10),(4,'Fixed',X+ax,-15,-10),
      (5,'Coupled',0,1.25,0),(6,'Coupled',0,-1.25,0),(7,'Coupled',X,1.25,0),(8,'Coupled',X,-1.25,0)]
    fn=f'md_{mode}_{N}_{dt}.txt'
    open(fn,'w').write("spike\n--- LINE TYPES ---\nName Diam MassDen EA BA/-zeta EI Cd Ca CdAx CaAx\n(-) (m) (kg/m) (N) (N-s/-) (N-m^2) (-) (-) (-) (-)\nchain 0.04 9.7 4.0e7 -0.8 0 1.2 1.0 0.2 0\n"
     "--- POINTS ---\nID Type X Y Z M V CdA CA\n(#) (-) (m) (m) (m) (kg) (m^3) (m^2) (-)\n"+''.join(f"{a} {b} {x} {y} {z} 0 0 0 0\n" for a,b,x,y,z in pts)+
     "--- LINES ---\nID LineType AttachA AttachB UnstrLen NumSegs Outputs\n(-) (-) (-) (-) (m) (-) (-)\n"+''.join(f"{i} chain {i} {i+4} 35.5 12 -\n" for i in (1,2,3,4))+
     f"--- OPTIONS ---\n0 writeLog\n0.0005 dtM\n1000 rho\n9.81 g\n10 WtrDpth\n3e6 kBot\n3e5 cBot\n2.0 dtIC\n100 TmaxIC\n--- end ---\n")
    fl=[(0,-L/2,1.25),(0,-L/2,-1.25),(N-1,L/2,1.25),(N-1,L/2,-1.25)]
    loc=[ch.ChVector3d(x,y,draft-H/2) for _,x,y in fl]
    st=lambda:(sum([[p.x,p.y,p.z] for p in (B[i].TransformPointLocalToParent(q) for (i,_,_),q in zip(fl,loc))],[]),
               sum([[p.x,p.y,p.z] for p in (B[i].PointSpeedLocalToParent(q) for (i,_,_),q in zip(fl,loc))],[]))
    md=moordyn.Create(fn); x,v=st(); moordyn.Init(md,x,[0.]*12)
V=ch.ChVector3d; tm=0; tc=0; log=[]; t0=time.time(); n=int(round(T/dt))
for it in range(n):
    t=it*dt; ramp=min(1,t/10) if moor else 1
    P=np.array([[*(lambda p:(p.x,p.y,p.z))(b.GetPos())] for b in B]); q=np.array([[*(lambda p:(p.e0,p.e1,p.e2,p.e3))(b.GetRot())] for b in B])
    v=np.array([[*(lambda p:(p.x,p.y,p.z))(b.GetPosDt())] for b in B]); om=np.array([[*(lambda p:(p.x,p.y,p.z))(b.GetAngVelParent())] for b in B])
    u=q[:,None,1:]; r=cell+2*np.cross(u,np.cross(u,cell[None])+q[:,None,:1]*cell[None])
    p=P[:,None]+r; vc=v[:,None]+np.cross(om[:,None],r); ph=k*p[...,0]-w*t
    eta=ramp*amp*np.cos(ph); uw=ramp*amp*w*np.cos(ph); ww=ramp*amp*w*np.sin(ph)
    f=np.zeros_like(p); f[...,2]=rho*g*dA*np.clip(eta-p[...,2],0,H)-cz*(vc[...,2]-ww)
    f[...,0]=-cxd*(vc[...,0]-uw)+ramp*Fw/25+rho*dA*np.clip(eta-p[...,2],0,H)*ramp*amp*w*w*np.sin(ph); f[...,1]=-cxd*vc[...,1]
    F=f.sum(1); M=np.cross(r,f).sum(1)
    if moor:
        a=time.time(); x,vv=st(); fm=np.array(moordyn.Step(md,x,vv,t,dt)).reshape(4,3); tm+=time.time()-a
    for i,b in enumerate(B):
        b.EmptyAccumulator(acc[i]); b.AccumulateForce(acc[i],V(*F[i]),b.GetPos(),False); b.AccumulateTorque(acc[i],V(*M[i]),False)
    if moor:
        for (i,_,_),ql,ff in zip(fl,loc,fm): B[i].AccumulateForce(acc[i],V(*ff),B[i].TransformPointLocalToParent(ql),False)
    a=time.time(); s.DoStepDynamics(dt); tc+=time.time()-a
    if it%5==0:
        R=[j.GetReaction2() for j in J]; R=[(r_,r_.force) for r_ in R]; hs=[np.sqrt(b_.x**2+b_.y**2+b_.z**2) for _,b_ in R]; hf=max(hs,default=0)
    log.append([t,P[N//2,2],P[0,0]-L/2,*( [fm[:,0].sum(),np.linalg.norm(fm[0])] if moor else [0,0]),hf,*([hs[0],-fm[:2,0].sum()-Fw*ramp] if J else [0,0])])
wall=time.time()-t0; D=np.array(log); np.save(f'out_{mode}_{N}_{dt}.npy',D)
print(f'{mode} N={N} T={T} dt={dt} wall={wall:.1f}s ratio={wall/T:.2f} chrono={tc:.1f} moordyn={tm:.1f} finite={np.isfinite(D).all()}')
if mode=='decay':
    zz=D[:,1]-(H/2-draft); up=np.where((zz[:-1]<0)&(zz[1:]>=0))[0]; tt=D[up,0]-zz[up]*dt/(zz[up+1]-zz[up])
    wn=np.sqrt(rho*g*A/m); ze=cz*25/(2*m*wn); print('  Td sim',np.diff(tt).mean(),'analytic',2*np.pi/(wn*np.sqrt(1-ze**2)),'final z err',zz[-1])
else:
    h=D[D[:,0]>.6*T]; print(f'  wind total={N*Fw:.0f}N  mean mooring Fx={h[:,3].mean():.0f}N  offset={h[:,2].mean():.2f}m  upwind line tension mean/max={h[:,4].mean():.0f}/{h[:,4].max():.0f}N  max hinge load={h[:,5].max():.0f}N; first hinge mean: solver={h[:,6].mean():.0f} statics={h[:,7].mean():.0f}N')
