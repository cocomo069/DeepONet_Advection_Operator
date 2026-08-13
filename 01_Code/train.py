"""train.py — DeepONet learning the solution operator of the 1D linear advection
equation u_t + c u_x = 0 (periodic): given an initial condition u0 sampled at fixed
sensors (branch net) and a query (x,t) (trunk net), predict u(x,t)=u0(x-ct). Trained on
many random ICs. Branch/trunk MLPs combined by inner product. Resumable. seed=2."""
import os,sys,numpy as np
sys.path.insert(0,os.path.abspath("../../_shared")); import mlkit as mk; import autograd.numpy as anp
import matplotlib.pyplot as plt
SEED=2; np.random.seed(SEED); mk.use_style()
FIG="../figures";ANI="../animations";RES="../results";[os.makedirs(d,exist_ok=True) for d in (FIG,ANI,RES)]
CKPT=f"{RES}/params_v3.npz"; CHUNK=int(os.environ.get("CHUNK","400")); FINAL=os.environ.get("FINAL","0")=="1"
m=32; c=1.0; xs=np.linspace(0,1,m,endpoint=False); p=32
def rand_ic(rng):
    u=np.zeros(m)
    for k in range(1,4): u+=rng.uniform(-1,1)*np.sin(2*np.pi*k*xs+rng.uniform(0,2*np.pi))/k
    return 0.9*u/(np.max(np.abs(u))+1e-9)
def u_at(u0,xq):  # periodic interpolation of sensor field
    return np.interp(xq%1.0, np.append(xs,1.0), np.append(u0,u0[0]))
rng=np.random.RandomState(SEED); B=120; Q=40
U0=np.array([rand_ic(rng) for _ in range(B)])
fid=[];XT=[];Y=[]
for i in range(B):
    xq=rng.uniform(0,1,Q); tq=rng.uniform(0,0.3,Q)
    for xx,ttq in zip(xq,tq):
        fid.append(i);XT.append([xx,ttq]);Y.append(u_at(U0[i],xx-c*ttq))
fid=np.array(fid);XT=np.array(XT);Y=np.array(Y)
# split by function
tr=fid<int(0.8*B); te=~tr
def phi_t(xt):                       # trunk Fourier features (advection = shifted modes)
    x=xt[:,0:1]; t=xt[:,1:2]; feats=[x,t]
    for k in (1,2,3): feats+= [anp.sin(2*np.pi*k*x),anp.cos(2*np.pi*k*x)]
    return anp.concatenate(feats,axis=1)
br=mk.init_mlp([m,64,64,p],seed=SEED); trk=mk.init_mlp([8,64,64,p],seed=SEED+1)
Ptmpl={"branch":br,"trunk":trk,"b0":np.zeros(1)}
def forward(P,U0s,xt,fids):
    Bf=mk.mlp_forward(P["branch"],U0s)          # (B,p)
    Tr=mk.mlp_forward(P["trunk"],phi_t(xt))     # (Ntot,p)
    return anp.sum(Bf[fids]*Tr,axis=1)+P["b0"][0]
def loss(P):
    pred=forward(P,U0,XT[tr],fid[tr]); return anp.mean((pred-Y[tr])**2)
P,hist,tot=mk.resume_adam(loss,Ptmpl,CKPT,chunk=(0 if FINAL else CHUNK),lr=3e-3)
if not FINAL:
    print(f"[03] step {tot} loss={hist[-1]:.4e}"); sys.exit(0)
pred_te=forward(P,U0,XT[te],fid[te]); rl2=mk.rel_l2(Y[te],pred_te); r2=mk.r2(Y[te],pred_te)
f,a=plt.subplots(figsize=(7,4)); a.semilogy(np.arange(len(hist))*6,hist,color=mk.ACCENT);a.set_xlabel("Adam step");a.set_ylabel("loss");a.set_title(f"DeepONet training ({tot} steps)")
mk.savefig(f,f"{FIG}/fig01_training_curve.png")
# full-field prediction for a test IC over x,t
i0=int(0.85*B); xg=np.linspace(0,1,80); tg=np.linspace(0,0.3,60); GX,GT=np.meshgrid(xg,tg)
xt=np.column_stack([GX.ravel(),GT.ravel()]); fids=np.full(len(xt),i0)
pf=forward(P,U0,xt,fids).reshape(GT.shape); true=np.array([[u_at(U0[i0],xx-c*tt) for xx in xg] for tt in tg])
f,ax=plt.subplots(1,3,figsize=(13,3.4))
for a,Z,tt in zip(ax,[true,pf,np.abs(true-pf)],["exact u0(x-ct)","DeepONet","|error|"]):
    im=a.imshow(Z,origin="lower",extent=[0,1,0,0.3],aspect="auto",cmap="magma" if "error" not in tt else "viridis");a.set_title(tt);a.set_xlabel("x");f.colorbar(im,ax=a,fraction=.046)
ax[0].set_ylabel("t"); f.suptitle(f"Advection operator (test rel L2={rl2:.2e})"); mk.savefig(f,f"{FIG}/fig02_spacetime.png")
f,a=plt.subplots(figsize=(8,4))
for tt in [0.0,0.15,0.3]:
    xt=np.column_stack([xg,np.full(80,tt)]);pp=forward(P,U0,xt,np.full(80,i0))
    a.plot(xg,[u_at(U0[i0],xx-c*tt) for xx in xg],color=mk.GOOD,alpha=.6);a.plot(xg,pp,'--',color=mk.ACCENT2)
a.plot([],[],color=mk.GOOD,label="exact");a.plot([],[],'--',color=mk.ACCENT2,label="DeepONet");a.legend();a.set_xlabel("x");a.set_title("Snapshots at t=0,0.15,0.3"); mk.savefig(f,f"{FIG}/fig03_snapshots.png")
f,a=plt.subplots(figsize=(5.2,5)); a.scatter(Y[te],pred_te,s=5,alpha=.3,color=mk.ACCENT);a.plot([-1,1],[-1,1],'--',color=mk.BAD);a.set_xlabel("exact");a.set_ylabel("DeepONet");a.set_title(f"Parity (R²={r2:.3f})")
mk.savefig(f,f"{FIG}/fig04_parity.png")
mk.save_metrics(f"{RES}/metrics.json",{"project":"03_DeepONet_Advection","seed":SEED,"sensors":m,"latent_p":p,
 "train_functions":int(0.8*B),"total_adam_steps":int(tot),"test_rel_l2":round(rl2,4),"test_R2":round(r2,4),"final_loss":round(hist[-1],6)})
print("DONE 03 | rel_l2=%.2e R2=%.4f"%(rl2,r2))
