"""A solver constructor must preserve both near and far CPU interactions."""
import numpy as np
from ferrofem import FerroFEM, MatrixFreeHybridGPUSolver, magnetite, normalize
from ferrofem.mesh import make_cube_mesh, merge_meshes


def test_matrixfree_reuse():
    import torch
    torch.set_num_threads(1)
    grain=make_cube_mesh(20e-9,2)
    mesh=merge_meshes([grain]*3,shifts=[(0,0,0),(30e-9,0,0),(130e-9,0,0)])
    model=FerroFEM(mesh,magnetite(20.),demag_backend='hybrid')
    assert len(model.demag._near_blocks)>3 and model.demag._far_pairs
    m=normalize(np.random.default_rng(504).normal(size=(mesh.n_nodes,3)))
    e,g=model.eg(m,in_kT=True)
    for precision,tol in [('fp64',1e-10),('mixed',1e-5)]:
        solver=MatrixFreeHybridGPUSolver(model,'cpu',precision=precision)
        after,grad=model.eg(m,in_kT=True)
        np.testing.assert_allclose(after,e,rtol=1e-12,atol=0)
        np.testing.assert_allclose(grad,g,rtol=1e-12,atol=1e-12)
        en,*gs=solver.eg_batch(*(torch.from_numpy(x[:,None].copy()) for x in m.T),
                              torch.zeros((3,1),dtype=torch.float64))
        assert abs(en.item()-e)<tol*abs(e)
        assert np.linalg.norm(torch.cat(gs,dim=1).numpy()-g)<tol*np.linalg.norm(g)


if __name__=='__main__':
    try:
        import torch
    except ModuleNotFoundError:
        print('SKIP: PyTorch required')
    else:
        test_matrixfree_reuse()
        print('PASS: matrix-free reuse, FP64 and mixed')
