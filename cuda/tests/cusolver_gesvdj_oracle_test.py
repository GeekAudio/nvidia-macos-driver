#!/usr/bin/env python3
"""CPU oracle for the one-sided real/complex Jacobi SVD kernels.

The reference mirrors the column rotations, conjugations, sorting, tolerance,
and full/economy factor construction used by gesvdj.cu. It checks the defining
SVD reconstruction and both factor orthogonality conditions without a GPU.
"""

from __future__ import annotations

import math
import struct


F32_EPS = 2.0 ** -23
F64_EPS = 2.0 ** -52


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def cast_value(x: complex | float, single: bool, complex_type: bool) -> complex | float:
    z = complex(x)
    if not complex_type:
        return f32(z.real) if single else float(z.real)
    cv = f32 if single else float
    return complex(cv(z.real), cv(z.imag))


def parts(x: complex | float) -> tuple[float, float]:
    z = complex(x)
    return z.real, z.imag


def cv(r: float, i: float, single: bool, complex_type: bool) -> complex | float:
    if not complex_type:
        return f32(r) if single else float(r)
    fn = f32 if single else float
    return complex(fn(r), fn(i))


def cadd(a, b, single, complex_type):
    ar, ai = parts(a)
    br, bi = parts(b)
    fn = f32 if single else float
    return cv(fn(ar + br), fn(ai + bi), single, complex_type)


def csub(a, b, single, complex_type):
    ar, ai = parts(a)
    br, bi = parts(b)
    fn = f32 if single else float
    return cv(fn(ar - br), fn(ai - bi), single, complex_type)


def cmul(a, b, single, complex_type):
    ar, ai = parts(a)
    br, bi = parts(b)
    fn = f32 if single else float
    real = fn(fn(ar * br) - fn(ai * bi))
    imag = fn(fn(ar * bi) + fn(ai * br))
    return cv(real, imag, single, complex_type)


def cscale(a, scale, single, complex_type):
    ar, ai = parts(a)
    fn = f32 if single else float
    factor = fn(scale)
    return cv(fn(ar * factor), fn(ai * factor), single, complex_type)


def cconj(a, complex_type):
    ar, ai = parts(a)
    return complex(ar, -ai) if complex_type else float(ar)


def abs2(a) -> float:
    ar, ai = parts(a)
    return ar * ar + ai * ai


def dot_conjugate(x, y) -> tuple[float, float]:
    real = imag = 0.0
    for a, b in zip(x, y):
        ar, ai = parts(a)
        br, bi = parts(b)
        real += ar * br + ai * bi
        imag += ar * bi - ai * br
    return real, imag


def norm2(x) -> float:
    return sum(abs2(v) for v in x)


def orthogonalize(cols, column, basis_columns, single, complex_type):
    for prior in basis_columns:
        dr, di = dot_conjugate(cols[prior], cols[column])
        coefficient = cv(dr, di, single, complex_type)
        cols[column] = [csub(y, cmul(x, coefficient, single, complex_type), single, complex_type)
                        for x, y in zip(cols[prior], cols[column])]
    return math.sqrt(norm2(cols[column]))


def seed_column(cols, column, rows, single, complex_type, eps, singular, k):
    threshold = 64.0 * eps
    for candidate in range(rows):
        cols[column] = [cv(1.0 if r == candidate else 0.0, 0.0, single, complex_type)
                        for r in range(rows)]
        basis = [i for i, value in enumerate(singular) if i < k and value > 0.0]
        basis.extend(i for i in range(column) if i not in basis)
        length = orthogonalize(cols, column, basis, single, complex_type)
        if length > threshold:
            cols[column] = [cscale(x, 1.0 / length, single, complex_type)
                            for x in cols[column]]
            return
    cols[column] = [cv(0.0, 0.0, single, complex_type) for _ in range(rows)]


def jacobi_svd(matrix, *, single, complex_type, tolerance, max_sweeps,
               vectors=True, econ=False, batched=False, sort_values=True):
    m = len(matrix)
    n = len(matrix[0]) if m else 0
    k = min(m, n)
    wide = m < n
    rows = max(m, n)
    eps = F32_EPS if single else F64_EPS
    a = [[cast_value(x, single, complex_type) for x in row] for row in matrix]
    b = []
    for column in range(k):
        if not wide:
            b.append([a[row][column] for row in range(rows)])
        else:
            b.append([cconj(a[column][row], complex_type) for row in range(rows)])
    matrix_scale = max((max(abs(parts(x)[0]), abs(parts(x)[1]))
                        for col in b for x in col), default=0.0)
    if matrix_scale:
        b = [[cscale(x, 1.0 / matrix_scale, single, complex_type) for x in col]
             for col in b]
    else:
        b = [[cv(0.0, 0.0, single, complex_type) for _ in range(rows)] for _ in range(k)]

    q = None
    if vectors:
        q = [[cv(1.0 if row == column else 0.0, 0.0, single, complex_type)
              for row in range(k)] for column in range(k)]

    converged = True
    executed_sweeps = 0
    residual = 1.0 if k > 1 else 0.0
    pair_tolerance = tolerance / math.sqrt(max(1, k - 1))
    for sweep in range(max_sweeps):
        changed = False
        sweep_residual = 0.0
        for left in range(k - 1):
            for right in range(left + 1, k):
                alpha = norm2(b[left])
                beta = norm2(b[right])
                gamma_r, gamma_i = dot_conjugate(b[left], b[right])
                gamma = math.sqrt(gamma_r * gamma_r + gamma_i * gamma_i)
                denom = math.sqrt(alpha * beta)
                relative = gamma / denom if denom else 0.0
                sweep_residual = max(sweep_residual, relative)
                if relative <= pair_tolerance or not gamma:
                    continue
                tau = (beta - alpha) / (2.0 * gamma)
                sign = -1.0 if tau < 0.0 else 1.0
                t = sign / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                phase = cv(gamma_r / gamma, -gamma_i / gamma, single, complex_type)
                inverse_phase = cconj(phase, complex_type)
                old_left = b[left]
                phased_right = [cmul(y, phase, single, complex_type) for y in b[right]]
                b[left] = [csub(cscale(x, c, single, complex_type),
                                cscale(y, s, single, complex_type), single, complex_type)
                           for x, y in zip(old_left, phased_right)]
                b[right] = [cmul(cadd(cscale(x, s, single, complex_type),
                                      cscale(y, c, single, complex_type), single, complex_type),
                                 inverse_phase, single, complex_type)
                            for x, y in zip(old_left, phased_right)]
                if vectors:
                    old_left_q = q[left]
                    phased_right_q = [cmul(y, phase, single, complex_type) for y in q[right]]
                    q[left] = [csub(cscale(x, c, single, complex_type),
                                    cscale(y, s, single, complex_type), single, complex_type)
                               for x, y in zip(old_left_q, phased_right_q)]
                    q[right] = [cmul(cadd(cscale(x, s, single, complex_type),
                                          cscale(y, c, single, complex_type), single, complex_type),
                                     inverse_phase, single, complex_type)
                                for x, y in zip(old_left_q, phased_right_q)]
                changed = True
        executed_sweeps = sweep + 1
        residual = sweep_residual
        converged = not changed
        if converged:
            break

    residual2 = 0.0
    matrix_norm2 = sum(norm2(col) for col in b)
    for left in range(k - 1):
        for right in range(left + 1, k):
            alpha, beta = norm2(b[left]), norm2(b[right])
            gr, gi = dot_conjugate(b[left], b[right])
            gamma2 = gr * gr + gi * gi
            if alpha > 0.0 and beta > 0.0:
                residual2 += gamma2 * (1.0 / alpha + 1.0 / beta)
    residual = matrix_scale * math.sqrt(residual2)
    matrix_norm = matrix_scale * math.sqrt(matrix_norm2)
    converged = residual <= tolerance * matrix_norm

    singular = [math.sqrt(norm2(col)) * matrix_scale for col in b]
    if not batched or sort_values:
        order = sorted(range(k), key=lambda j: singular[j], reverse=True)
        b = [b[j] for j in order]
        singular = [singular[j] for j in order]
        if vectors:
            q = [q[j] for j in order]
    b = [[cscale(x, 1.0 / math.sqrt(norm2(col)), single, complex_type)
          for x in col] if norm2(col) > 0 else col[:] for col in b]
    info = 0 if converged else k + 1

    if not vectors:
        return {"s": singular, "u": None, "v": None, "info": info,
                "residual": residual, "sweeps": executed_sweeps}

    factor_cols = k if econ else rows
    factor = [col[:] if j < k else [cv(0.0, 0.0, single, complex_type) for _ in range(rows)]
              for j, col in enumerate(b)]
    factor.extend([[cv(0.0, 0.0, single, complex_type) for _ in range(rows)]
                   for _ in range(factor_cols - len(factor))])
    for column in range(factor_cols):
        use_seed = column >= k
        if column < k:
            length = math.sqrt(norm2(factor[column]))
            if length > 0.0:
                factor[column] = [cscale(x, 1.0 / length, single, complex_type)
                                  for x in factor[column]]
            else:
                use_seed = True
        if use_seed:
            seed_column(factor, column, rows, single, complex_type, eps, singular, k)

    def columns_to_rows(cols, row_count, col_count):
        return [[cols[col][row] for col in range(col_count)] for row in range(row_count)]

    if not wide:
        u_rows = m if not econ else k
        v_rows = n if not econ else k
        u = columns_to_rows(factor, m, u_rows)
        v = columns_to_rows(q, n, v_rows)
    else:
        u = columns_to_rows(q, m, k)
        v = columns_to_rows(factor, n, factor_cols)
    return {"s": singular, "u": u, "v": v, "info": info,
            "residual": residual, "sweeps": executed_sweeps}


def check_result(matrix, result, tolerance, *, single, complex_type, econ):
    m, n = len(matrix), len(matrix[0])
    k = min(m, n)
    u, v, singular = result["u"], result["v"], result["s"]
    assert result["info"] == 0, result
    assert len(singular) == k
    assert all(s >= 0.0 for s in singular)
    assert all(singular[i] >= singular[i + 1] for i in range(k - 1))
    ur, uc = len(u), len(u[0])
    vr, vc = len(v), len(v[0])
    assert (ur, uc) == (m, k if econ else m), (ur, uc, m, k, econ)
    assert (vr, vc) == (n, k if econ else n), (vr, vc, n, k, econ)

    for factor in (u, v):
        cols = len(factor[0])
        for i in range(cols):
            for j in range(cols):
                dr, di = dot_conjugate([factor[r][i] for r in range(len(factor))],
                                       [factor[r][j] for r in range(len(factor))])
                expected = 1.0 if i == j else 0.0
                assert abs(dr - expected) <= tolerance and abs(di) <= tolerance, (i, j, dr, di)

    residual2 = 0.0
    norm2_a = 0.0
    for i in range(m):
        for j in range(n):
            reconstructed = sum(u[i][q] * singular[q] * complex(v[j][q]).conjugate()
                                for q in range(k))
            residual2 += abs(complex(matrix[i][j]) - reconstructed) ** 2
            norm2_a += abs(complex(matrix[i][j])) ** 2
    relative = math.sqrt(residual2 / max(norm2_a, 1e-300))
    assert relative <= tolerance * 20, relative


def main():
    real_cases = [
        [[1, 2], [3, 4], [5, 7]],
        [[1, 2, 0], [3, -1, 4]],
        [[2, 0], [0, 2]],
        [[1, 2], [2, 4], [3, 6]],
        [[0, 0], [0, 0], [0, 0]],
        [[1e30, 2e30], [-3e30, 1e30], [5e29, -8e29]],
    ]
    complex_cases = [
        [[1+2j, 2-1j], [3+0.5j, -2+4j], [0.5-1j, 1+3j]],
        [[1+1j, 2-2j, -1+0.5j], [3-1j, -2+3j, 4+2j]],
        [[1+2j, 2+4j], [2-1j, 4-2j], [3+0j, 6+0j]],
        [[0j, 0j], [0j, 0j]],
    ]
    cases = 0
    for single, complex_type in ((True, False), (False, False),
                                 (True, True), (False, True)):
        eps = F32_EPS if single else F64_EPS
        tol = eps
        matrices = complex_cases if complex_type else real_cases
        for matrix in matrices:
            result = jacobi_svd(matrix, single=single, complex_type=complex_type,
                                tolerance=tol, max_sweeps=100, vectors=True,
                                econ=False)
            check_result(matrix, result, 2e-5 if single else 2e-12,
                         single=single, complex_type=complex_type, econ=False)
            economy = jacobi_svd(matrix, single=single, complex_type=complex_type,
                                 tolerance=tol, max_sweeps=100, vectors=True,
                                 econ=True)
            check_result(matrix, economy, 2e-5 if single else 2e-12,
                         single=single, complex_type=complex_type, econ=True)
            values_only = jacobi_svd(matrix, single=single, complex_type=complex_type,
                                     tolerance=tol, max_sweeps=100, vectors=False)
            assert values_only["info"] == 0
            assert all(abs(a - b) <= (2e-5 if single else 2e-12)
                       for a, b in zip(result["s"], values_only["s"]))
            cases += 3

        # One batch launch handles a heterogeneous mix of tall, wide, and square
        # matrices in the scalar API; sorting can be disabled without changing
        # the SVD reconstruction or the per-matrix info value.
        batch = matrices[:3]
        for matrix in batch:
            batched = jacobi_svd(matrix, single=single, complex_type=complex_type,
                                 tolerance=tol, max_sweeps=100, vectors=True,
                                 econ=False, batched=True, sort_values=False)
            check_unsorted(matrix, batched, 2e-5 if single else 2e-12)
            cases += 1

        hard = [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
        unfinished = jacobi_svd(hard, single=single, complex_type=complex_type,
                                tolerance=tol, max_sweeps=0, vectors=False)
        assert unfinished["info"] == 3, unfinished
        cases += 1

    print(f"S/D/C/Z one-sided Jacobi CPU oracle passed: {cases} cases")


def check_unsorted(matrix, result, tolerance):
    assert result["info"] == 0, result
    m, n = len(matrix), len(matrix[0])
    k = min(m, n)
    u, v = result["u"], result["v"]
    assert len(u) == m and len(v) == n
    error2 = norm2([matrix[i][j] - sum(u[i][q] * result["s"][q] *
                                      complex(v[j][q]).conjugate()
                                      for q in range(k))
                    for i in range(m) for j in range(n)])
    base = sum(abs(complex(matrix[i][j])) ** 2 for i in range(m) for j in range(n))
    assert math.sqrt(error2 / max(base, 1e-300)) <= tolerance * 20


if __name__ == "__main__":
    main()
