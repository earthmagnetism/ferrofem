
import numpy as np, torch
import ferrofem as ff
mesh = ff.make_cube_mesh(8e-9, 6)
assert 2*mesh.n_nodes >= 512
mat = dict(Ms=4.8e5, A=1.33e-11, K1=0., Ku=2e4, Ku2=5e4, T_K=300.)
z = np.tile([0.,0.,1.], (mesh.n_nodes,1))
x = z[:,::-1].copy()
cpu = ff.FerroFEM(mesh, mat, use_demag=False)
gpu = ff.make_model(mesh, mat, device='cuda', use_demag=False)
assert gpu.device.type == 'cuda'
a = [.01,.1,.5]
r, _ = ff.compute_htst_multi_alpha(cpu,z,x,a)
g, _ = ff.compute_htst_multi_alpha(gpu,z,x,a)
for alpha in a:
    for key in ('lambda_plus','f0_Hz','omega_0'):
        ref = getattr(r[alpha],key)
        val = getattr(g[alpha],key)
        print(alpha,key,val,'relative error',abs(val/ref-1))
        np.testing.assert_allclose(val,ref,rtol=1e-6,atol=0.)
