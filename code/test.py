import torch
from space import MatrixSpace
hyp, flat = MatrixSpace(1, -1.0), MatrixSpace(1, 0.0)
cases = {
    'norm@0':        lambda z: MatrixSpace._norm(z).sum(),
    'normalize@0':   lambda z: hyp.normalize(z).sum(),
    'expmap0@0':     lambda z: hyp.expmap0(z).sum(),
    'logmap0@0':     lambda z: hyp.logmap0(z).sum(),
    'hyp d(q,q)':    lambda z: hyp.geodesic_distance(z + 0.1, z + 0.1).sum(),
    'flat d(q,q)':   lambda z: flat.geodesic_distance(z, z).sum(),
}
for dt in (torch.float32, torch.float64):
    for name, f in cases.items():
        z = torch.zeros(4, requires_grad=True, dtype=dt)
        f(z).backward()
        print(dt, name, 'NaN' if z.grad.isnan().any() else 'ok', z.grad.abs().max().item())