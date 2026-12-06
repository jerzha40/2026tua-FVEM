"""二维矩形网格 FVEM：Q1、Q2 普通对偶剖分、Q2 Gauss 对偶剖分。

模型：-Delta u = 2*pi^2*sin(pi*x)*sin(pi*y), Omega=(0,1)^2,
边界 u=0。每个格式输出真实 L2 误差和 H1 半范数误差及收敛阶。
需要 numpy, scipy；运行 python fvem_2d_three_schemes.py。
输出 CSV 和 Markdown 到脚本所在目录，不修改上一份作业。
"""
from pathlib import Path
import csv
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, kron
from scipy.sparse.linalg import spsolve

MESH_SIZES = (4, 8, 16, 32, 64)
OUT_DIR = Path(__file__).resolve().parent
SCHEMES = (
    ('q1', '双一次 FVEM（Q1）', 1, (0.5,)),
    ('q2_original', '双二次 FVEM（普通对偶剖分）', 2, (0.25, 0.75)),
    ('q2_gauss', '双二次 FVEM（Gauss 对偶剖分）', 2,
     ((1-1/math.sqrt(3))/2, (1+1/math.sqrt(3))/2)),
)


def basis(t, degree):
    """参考元 [0,1] 的 Lagrange 形函数，最后一维是局部自由度。"""
    t = np.asarray(t)
    if degree == 1:
        return np.stack((1-t, t), axis=-1)
    if degree == 2:
        return np.stack(((2*t-1)*(t-1), 4*t*(1-t), t*(2*t-1)), axis=-1)
    raise ValueError('degree must be 1 or 2')


def grad_basis(t, degree):
    """对参考坐标 t 的导数；实际坐标导数需除以 h。"""
    t = np.asarray(t)
    if degree == 1:
        return np.stack((-np.ones_like(t), np.ones_like(t)), axis=-1)
    if degree == 2:
        return np.stack((4*t-3, 4-8*t, 4*t-1), axis=-1)
    raise ValueError('degree must be 1 or 2')


def assemble_1d(n, degree, cuts):
    """K: 一维通量矩阵；M: 对偶子区间上的形函数积分矩阵。

    K 的局部行只计算真正的对偶边界（cuts），不在主单元端点
    计算通量，因为这些端点位于跨单元的控制体积内部。
    M 的局部行则积分该控制体积与当前主单元的交集。
    """
    h = 1/n
    p = degree
    size = p*n+1
    bounds = (0., *cuts, 1.)
    kl = np.zeros((p+1, p+1))
    ml = np.zeros_like(kl)
    q, w = leggauss(3)  # 精确积分次数 <= 2 的形函数
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        if i > 0:
            kl[i] += grad_basis(a, p)/h
        if i < p:
            kl[i] -= grad_basis(b, p)/h
        t = (a+b)/2 + (b-a)*q/2
        ml[i] = h*(b-a)/2 * (w @ basis(t, p))
    ids = p*np.arange(n)[:, None] + np.arange(p+1)[None, :]
    rows = np.broadcast_to(ids[:, :, None], (n,p+1,p+1)).ravel()
    cols = np.broadcast_to(ids[:, None, :], (n,p+1,p+1)).ravel()
    def assemble(local):
        data = np.broadcast_to(local, (n,p+1,p+1)).ravel()
        return coo_matrix((data, (rows, cols)), shape=(size,size)).tocsr()
    K, M = assemble(kl), assemble(ml)
    # 内部控制体积边界；边界自由度直接置零。
    g = ((np.arange(n)[:,None]+np.array(cuts))/n).ravel()
    # b_i = int_{g[i-1]}^{g[i]} sin(pi*x) dx (精确积分)
    b = (np.cos(np.pi*g[:-1])-np.cos(np.pi*g[1:]))/np.pi
    return K[1:-1,1:-1], M[1:-1,1:-1], b


def solve_fvem(n, degree, cuts):
    """二维通量平衡，U[y_index, x_index]；零 Dirichlet 边界。"""
    K, M, b = assemble_1d(n, degree, cuts)
    # 水平/垂直方向的通量分别积分，两个方向相加。
    A = kron(M, K, format='csr') + kron(K, M, format='csr')
    F = (2*np.pi**2 * np.outer(b,b)).ravel()
    interior = spsolve(A, F)
    if not np.all(np.isfinite(interior)):
        raise RuntimeError('Non-finite solution')
    residual = np.linalg.norm(A@interior-F)/np.linalg.norm(F)
    if residual > 1e-8:
        raise RuntimeError(f'Large relative residual: {residual}')
    U = np.zeros((degree*n+1, degree*n+1))
    U[1:-1,1:-1] = interior.reshape(degree*n-1, degree*n-1)
    return U


def error_norms(n, U, degree, quadrature_order=8):
    """真实全局 L2 与 H1 半范数；独立高阶张量积 Gauss 积分。"""
    q, w = leggauss(quadrature_order)
    t, w = (q+1)/2, w/2
    h = 1/n
    B, D = basis(t, degree), grad_basis(t, degree)/h
    coords = h*(np.arange(n)[:,None]+t[None,:])
    s, c = np.sin(np.pi*coords), np.pi*np.cos(np.pi*coords)
    ids = degree*np.arange(n)[:,None]+np.arange(degree+1)
    # 按 y 单元逐行积分，避免构造整个二维网格的四维大数组。
    l2_sq, h1_sq = 0., 0.
    for ey in range(n):
        # local[ex, iy, ix]
        local = U[ids[ey][None,:,None], ids[:,None,:]]
        uh = np.einsum('ai,eij,bj->eab', B,local,B)
        ux = np.einsum('ai,eij,bj->eab', B,local,D)
        uy = np.einsum('ai,eij,bj->eab', D,local,B)
        e0 = s[ey][None,:,None]*s[:,None,:]-uh
        ex = s[ey][None,:,None]*c[:,None,:]-ux
        ey_err = c[ey][None,:,None]*s[:,None,:]-uy
        l2_sq += h*h*np.einsum('a,b,eab->',w,w,e0**2)
        h1_sq += h*h*np.einsum('a,b,eab->',w,w,ex**2+ey_err**2)
    return math.sqrt(l2_sq), math.sqrt(h1_sq)


def run_scheme(degree, cuts):
    records = []
    last = None
    for n in MESH_SIZES:
        U = solve_fvem(n, degree, cuts)
        e0, e1 = error_norms(n,U,degree)
        p0 = None if last is None else math.log(last[1]/e0)/math.log(n/last[0])
        p1 = None if last is None else math.log(last[2]/e1)/math.log(n/last[0])
        records.append(dict(n=n,h=1/n,L2_error=e0,L2_order=p0,
                            H1_semi_error=e1,H1_semi_order=p1))
        last = n,e0,e1
    return records


def markdown_table(records):
    lines = ['| N | h | L2误差 | L2阶 | H1半范数误差 | H1阶 |',
             '|---:|---:|---:|---:|---:|---:|']
    def order(v):
        return '—' if v is None else f'{v:.4f}'
    for r in records:
        lines.append(f"| {r['n']} | {r['h']:.6f} | {r['L2_error']:.6e} | "
                     f"{order(r['L2_order'])} | {r['H1_semi_error']:.6e} | "
                     f"{order(r['H1_semi_order'])} |")
    return '\n'.join(lines)


def main():
    report = ['# 二维矩形网格 FVEM 收敛实验', '',
              r'$-\Delta u=f$，$u=\sin(\pi x)\sin(\pi y)$，$f=2\pi^2u$，'
              r'$\Omega=(0,1)^2$，齐次 Dirichlet 边界。', '',
              'N 为每个坐标方向的主单元数，h=1/N。', '',
              r'误差为 $\|u-u_h\|_0$ 和 $|u-u_h|_1$；阶数为相邻网格误差比的以 2 为底的对数。', '',
              '普通 Q2 取四分点（沿用一维实验约定），Gauss Q2 取两点 Gauss 分界点。', '']
    for key, title, degree, cuts in SCHEMES:
        records = run_scheme(degree,cuts)
        table = markdown_table(records)
        print(f'\n{title}\n{table}')
        report.extend([f'## {title}', '', '参考分界点：'+', '.join(f'{v:.9f}' for v in cuts), '', table, ''])
        with (OUT_DIR/f'fvem_2d_{key}.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            writer = csv.DictWriter(fp,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (OUT_DIR/'fvem_2d_three_tables.md').write_text('\n'.join(report),encoding='utf-8')


if __name__ == '__main__':
    main()
