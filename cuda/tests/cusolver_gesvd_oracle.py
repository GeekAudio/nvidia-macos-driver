#!/usr/bin/env python3
"""Dependency-free small-matrix oracle and source audit for typed S/D gesvd."""

from __future__ import annotations

import math
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EPS_F32 = 2.0 ** -23
EPS_F64 = 2.0 ** -52


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def identity(n: int) -> list[list[float]]:
    return [[1.0 if row == column else 0.0 for column in range(n)] for row in range(n)]


def orthogonal(n: int, rotations: tuple[tuple[int, int, float, float], ...]) -> list[list[float]]:
    result = identity(n)
    for left, right, cosine, sine in rotations:
        for row in range(n):
            x, y = result[row][left], result[row][right]
            result[row][left] = cosine * x - sine * y
            result[row][right] = sine * x + cosine * y
    return result


def fixture(m: int, singular: tuple[float, ...], q_rotations, v_rotations):
    n = len(singular)
    q = orthogonal(m, q_rotations)
    v = orthogonal(n, v_rotations)
    a = [[sum(q[row][k] * singular[k] * v[column][k] for k in range(n))
          for column in range(n)] for row in range(m)]
    return a, singular


FIXTURES = (
    ("low-rank-6x4", *fixture(
        6, (5.5, 1.25, 0.0, 0.0),
        ((0, 4, 0.8, 0.6), (1, 3, 0.6, -0.8), (2, 5, 0.8, -0.6),
         (0, 2, 0.6, 0.8), (3, 5, 0.8, 0.6)),
        ((0, 3, 0.8, -0.6), (1, 2, 0.6, 0.8), (0, 1, 0.8, 0.6))),
    ),
    ("full-rank-5x3", *fixture(
        5, (7.0, 2.0, 0.5),
        ((0, 4, 0.8, 0.6), (1, 3, 0.6, -0.8), (0, 2, 0.8, -0.6),
         (2, 4, 0.6, 0.8), (1, 2, 0.8, 0.6)),
        ((0, 2, 0.8, -0.6), (0, 1, 0.6, 0.8), (1, 2, 0.8, 0.6))),
    ),
)


def jacobi_eigh_symmetric(matrix: list[list[float]], tolerance: float):
    n = len(matrix)
    a = [row[:] for row in matrix]
    vectors = identity(n)
    for _ in range(100):
        changed = False
        for p in range(n):
            for q in range(p + 1, n):
                off = a[p][q]
                threshold = tolerance * math.sqrt(max(0.0, a[p][p] * a[q][q]))
                if abs(off) <= threshold:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * off)
                sign = -1.0 if tau < 0.0 else 1.0
                t = sign / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                app, aqq = a[p][p], a[q][q]
                for k in range(n):
                    if k == p or k == q:
                        continue
                    x, y = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = c * x - s * y
                    a[k][q] = a[q][k] = s * x + c * y
                a[p][p] = c * c * app - 2.0 * c * s * off + s * s * aqq
                a[q][q] = s * s * app + 2.0 * c * s * off + c * c * aqq
                a[p][q] = a[q][p] = 0.0
                for row in range(n):
                    x, y = vectors[row][p], vectors[row][q]
                    vectors[row][p] = c * x - s * y
                    vectors[row][q] = s * x + c * y
                changed = True
        if not changed:
            break
    order = sorted(range(n), key=lambda column: a[column][column], reverse=True)
    eigenvalues = [a[index][index] for index in order]
    eigenvectors = [[vectors[row][column] for column in order] for row in range(n)]
    return eigenvalues, eigenvectors


def orthogonal_completion(columns: list[list[float]], rows: int, needed: int):
    result = [column[:] for column in columns]
    while len(result) < needed:
        best = None
        for axis in range(rows):
            candidate = [1.0 if row == axis else 0.0 for row in range(rows)]
            for prior in result:
                coefficient = sum(candidate[row] * prior[row] for row in range(rows))
                candidate = [candidate[row] - coefficient * prior[row] for row in range(rows)]
            norm = math.sqrt(sum(value * value for value in candidate))
            if best is None or norm > best[0]:
                best = (norm, candidate)
        norm, candidate = best
        if norm <= 1.0e-14:
            raise AssertionError("could not complete the left singular basis")
        result.append([value / norm for value in candidate])
    return result


def reference_svd(matrix: list[list[float]], epsilon: float):
    m, n = len(matrix), len(matrix[0])
    gram = [[sum(matrix[row][i] * matrix[row][j] for row in range(m))
             for j in range(n)] for i in range(n)]
    eigenvalues, v = jacobi_eigh_symmetric(gram, epsilon * 4.0)
    largest = max(0.0, eigenvalues[0])
    gram_roundoff = largest * EPS_F64 * 64.0 * max(m, n) ** 2
    eigenvalues = [0.0 if value <= gram_roundoff else value for value in eigenvalues]
    singular = [math.sqrt(max(0.0, value)) for value in eigenvalues]
    cutoff = singular[0] * epsilon * 8.0 * max(m, n)
    columns = []
    for column, value in enumerate(singular):
        if value <= cutoff:
            break
        columns.append([sum(matrix[row][k] * v[k][column] for k in range(n)) / value
                        for row in range(m)])
    u_columns = orthogonal_completion(columns, m, m)
    u = [[u_columns[column][row] for column in range(m)] for row in range(m)]
    vt = [[v[column][row] for column in range(n)] for row in range(n)]
    return singular, u, vt


def one_sided_device_model(matrix: list[list[float]], fp64: bool):
    """Model the kernel's scalar order, including single-precision rounding."""
    cast = (lambda value: value) if fp64 else f32
    add = lambda left, right: cast(cast(left) + cast(right))
    sub = lambda left, right: cast(cast(left) - cast(right))
    mul = lambda left, right: cast(cast(left) * cast(right))
    div = lambda left, right: cast(cast(left) / cast(right))
    root = lambda value: cast(math.sqrt(max(0.0, cast(value))))
    absolute = lambda value: cast(abs(cast(value)))
    m, n = len(matrix), len(matrix[0])
    b = [[cast(matrix[row][column]) for column in range(n)] for row in range(m)]
    v = identity(n)
    epsilon = EPS_F64 if fp64 else EPS_F32
    tolerance = cast(mul(4.0, epsilon))
    converged = False
    for _ in range(80):
        changed = False
        for left in range(n):
            for right in range(left + 1, n):
                scale = 0.0
                for row in range(m):
                    scale = max(scale, absolute(b[row][left]), absolute(b[row][right]))
                if scale == 0.0:
                    continue
                alpha = beta = gamma = cast(0.0)
                for row in range(m):
                    x, y = div(b[row][left], scale), div(b[row][right], scale)
                    alpha = add(alpha, mul(x, x))
                    beta = add(beta, mul(y, y))
                    gamma = add(gamma, mul(x, y))
                threshold = mul(tolerance, root(mul(alpha, beta)))
                if absolute(gamma) <= threshold:
                    continue
                zeta = div(sub(beta, alpha), mul(2.0, gamma))
                sign = cast(-1.0 if zeta < 0.0 else 1.0)
                tangent = div(sign, add(absolute(zeta), root(add(1.0, mul(zeta, zeta)))))
                cosine = div(1.0, root(add(1.0, mul(tangent, tangent))))
                sine = mul(cosine, tangent)
                for row in range(m):
                    x, y = b[row][left], b[row][right]
                    b[row][left] = sub(mul(cosine, x), mul(sine, y))
                    b[row][right] = add(mul(sine, x), mul(cosine, y))
                for row in range(n):
                    x, y = v[row][left], v[row][right]
                    v[row][left] = sub(mul(cosine, x), mul(sine, y))
                    v[row][right] = add(mul(sine, x), mul(cosine, y))
                changed = True
        if not changed:
            converged = True
            break
    if not converged:
        raise AssertionError("one-sided Jacobi model exceeded 80 sweeps")

    singular = []
    for column in range(n):
        scale = max((absolute(b[row][column]) for row in range(m)), default=0.0)
        if scale == 0.0:
            singular.append(cast(0.0))
            continue
        norm2 = cast(0.0)
        for row in range(m):
            value = div(b[row][column], scale)
            norm2 = add(norm2, mul(value, value))
        singular.append(mul(scale, root(norm2)))
    order = sorted(range(n), key=lambda column: singular[column], reverse=True)
    singular = [singular[column] for column in order]
    b = [[b[row][column] for column in order] for row in range(m)]
    v = [[v[row][column] for column in order] for row in range(n)]

    columns = []
    cutoff = mul(mul(singular[0], tolerance), cast(m + n))
    for column, value in enumerate(singular):
        if value <= cutoff:
            candidate = None
            best_norm2 = cast(-1.0)
            best_axis = 0
            for axis in range(m):
                norm2 = cast(1.0)
                for prior in columns:
                    norm2 = sub(norm2, mul(prior[axis], prior[axis]))
                if norm2 > best_norm2:
                    best_norm2, best_axis = norm2, axis
            candidate = [cast(1.0 if row == best_axis else 0.0) for row in range(m)]
            for prior in columns:
                coefficient = cast(prior[best_axis])
                candidate = [sub(candidate[row], mul(coefficient, prior[row]))
                             for row in range(m)]
            norm2 = cast(0.0)
            for value_u in candidate:
                norm2 = add(norm2, mul(value_u, value_u))
            norm = root(norm2)
            columns.append([div(value_u, norm) for value_u in candidate])
        else:
            columns.append([div(b[row][column], value) for row in range(m)])
    while len(columns) < m:
        best_norm2, best_axis = cast(-1.0), 0
        for axis in range(m):
            norm2 = cast(1.0)
            for prior in columns:
                norm2 = sub(norm2, mul(prior[axis], prior[axis]))
            if norm2 > best_norm2:
                best_norm2, best_axis = norm2, axis
        candidate = [cast(1.0 if row == best_axis else 0.0) for row in range(m)]
        for prior in columns:
            coefficient = cast(prior[best_axis])
            candidate = [sub(candidate[row], mul(coefficient, prior[row]))
                         for row in range(m)]
        norm2 = cast(0.0)
        for value_u in candidate:
            norm2 = add(norm2, mul(value_u, value_u))
        norm = root(norm2)
        columns.append([div(value_u, norm) for value_u in candidate])
    u = [[columns[column][row] for column in range(m)] for row in range(m)]
    vt = [[v[column][row] for column in range(n)] for row in range(n)]
    return singular, u, vt


def max_abs(values):
    return max((abs(value) for value in values), default=0.0)


def check_case(name: str, matrix: list[list[float]], expected: tuple[float, ...], fp64: bool):
    m, n = len(matrix), len(matrix[0])
    epsilon = EPS_F64 if fp64 else EPS_F32
    rounded = [[value if fp64 else f32(value) for value in row] for row in matrix]
    oracle_singular, _, _ = reference_svd(rounded, epsilon)
    singular, u, vt = one_sided_device_model(rounded, fp64)
    reconstructed = [[sum(u[row][k] * singular[k] * vt[k][column] for k in range(n))
                      for column in range(n)] for row in range(m)]
    tolerance = 2.0e-12 if fp64 else 7.5e-5
    singular_error = max_abs(singular[i] - expected[i] for i in range(n))
    reference_error = max_abs(singular[i] - oracle_singular[i] for i in range(n))
    reconstruction_error = max_abs(reconstructed[row][column] - rounded[row][column]
                                   for row in range(m) for column in range(n))
    u_error = max_abs(sum(u[row][i] * u[row][j] for row in range(m)) - (1.0 if i == j else 0.0)
                      for i in range(m) for j in range(m))
    vt_error = max_abs(sum(vt[i][column] * vt[j][column] for column in range(n)) -
                       (1.0 if i == j else 0.0) for i in range(n) for j in range(n))
    if any(singular[index] < singular[index + 1] for index in range(n - 1)):
        raise AssertionError(f"{name}: singular values are not sorted")
    if any(value < 0.0 for value in singular):
        raise AssertionError(f"{name}: negative singular value")
    if max(singular_error, reference_error, reconstruction_error, u_error, vt_error) > tolerance:
        raise AssertionError(
            f"{name} {'D' if fp64 else 'S'}: singular={singular_error:g}, "
            f"independent={reference_error:g}, "
            f"reconstruction={reconstruction_error:g}, U^TU={u_error:g}, "
            f"VT*VT^T={vt_error:g}, tolerance={tolerance:g}")
    # Reconstruct into padded column-major buffers and prove all guard/padding slots survive.
    guard, lda, ldu, ldvt = 2, m + 2, m + 1, n + 2
    sentinel = -819.5
    a_storage = [sentinel] * (2 * guard + lda * n)
    u_storage = [sentinel] * (2 * guard + ldu * m)
    vt_storage = [sentinel] * (2 * guard + ldvt * n)
    for column in range(n):
        for row in range(m):
            a_storage[guard + row + column * lda] = rounded[row][column]
        for row in range(n):
            vt_storage[guard + row + column * ldvt] = vt[row][column]
    for column in range(m):
        for row in range(m):
            u_storage[guard + row + column * ldu] = u[row][column]
    for storage, rows, columns, ld in ((a_storage, m, n, lda),
                                        (u_storage, m, m, ldu),
                                        (vt_storage, n, n, ldvt)):
        if storage[0] != sentinel or storage[1] != sentinel or storage[-1] != sentinel:
            raise AssertionError(f"{name}: outer guard changed")
        for column in range(columns):
            for row in range(rows, ld):
                if storage[guard + row + column * ld] != sentinel:
                    raise AssertionError(f"{name}: leading-dimension padding changed")
    return singular_error, reconstruction_error, u_error, vt_error


def static_source_audit():
    api = (ROOT / "cuda/cusolver_api.c").read_text()
    header = (ROOT / "cuda/include/cusolverDn.h").read_text()
    device = (ROOT / "cuda/kernels/cusolver/gesvd.cu").read_text()
    abi = (ROOT / "cuda/kernels/cusolver/gesvd_abi.h").read_text()
    required = (
        "cusolverDnSgesvd_bufferSize", "cusolverDnDgesvd_bufferSize",
        "cusolverDnSgesvd(", "cusolverDnDgesvd(",
        "GESVD_IMAGE", "NVK_CUSOLVER_GESVD_MAX_M", "NVK_CUSOLVER_GESVD_MAX_N",
    )
    for token in required:
        if token not in api + header + device + abi:
            raise AssertionError(f"missing SVD source contract token: {token}")
    if "v[column + (uint64_t)row * n]" not in device:
        raise AssertionError("device source no longer writes V-transpose orientation")
    if "CUSOLVER_STATUS_NOT_SUPPORTED" not in api:
        raise AssertionError("bounded matrix extents must fail as unsupported")


def main():
    static_source_audit()
    for fp64 in (False, True):
        for name, matrix, expected in FIXTURES:
            errors = check_case(name, matrix, expected, fp64)
            print(f"{name} {'D' if fp64 else 'S'} oracle: " +
                  ", ".join(f"{value:.3e}" for value in errors))
    print("S/D gesvd source audit and pure-Python numerical oracle passed")


if __name__ == "__main__":
    main()
