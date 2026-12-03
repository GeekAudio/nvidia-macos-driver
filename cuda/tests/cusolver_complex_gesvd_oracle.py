#!/usr/bin/env python3
"""CPU reference and property checks for the bounded complex Jacobi GESVD."""

from __future__ import annotations

import math
import random


EPS32 = 1.1920928955078125e-7
EPS64 = 2.2204460492503131e-16


def adjoint(matrix: list[list[complex]]) -> list[list[complex]]:
    return [[matrix[row][column].conjugate() for row in range(len(matrix))]
            for column in range(len(matrix[0]))]


def matmul(left: list[list[complex]], right: list[list[complex]]):
    return [[sum(left[row][k] * right[k][column]
                 for k in range(len(right)))
             for column in range(len(right[0]))]
            for row in range(len(left))]


def jacobi_symmetric_eigenvalues(matrix: list[list[float]], epsilon: float):
    """Independent real-symmetric Jacobi path for the Hermitian Gram matrix."""
    a = [row[:] for row in matrix]
    n = len(a)
    if n < 2:
        return [a[0][0]] if n else []
    for _ in range(100):
        largest = max(abs(a[p][q]) for p in range(n) for q in range(p + 1, n))
        diagonal_scale = max(1.0, max(abs(a[i][i]) for i in range(n)))
        if largest <= epsilon * diagonal_scale * 8.0:
            return sorted((a[i][i] for i in range(n)), reverse=True)
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= epsilon * diagonal_scale:
                    continue
                tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                sign = -1.0 if tau < 0.0 else 1.0
                tangent = sign / (abs(tau) + math.sqrt(1.0 + tau * tau))
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                app, aqq = a[p][p], a[q][q]
                a[p][p] = app - tangent * apq
                a[q][q] = aqq + tangent * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = cosine * akp - sine * akq
                    a[k][q] = a[q][k] = sine * akp + cosine * akq
    raise AssertionError("independent symmetric Jacobi reference did not converge")


def independent_singular_values(matrix: list[list[complex]], epsilon: float):
    m, n = len(matrix), len(matrix[0])
    gram = [[sum(matrix[row][left].conjugate() * matrix[row][right]
                 for row in range(m)) for right in range(n)]
            for left in range(n)]
    # Real representation of H=R+iI is [[R,-I],[I,R]]. Each Hermitian
    # eigenvalue appears twice in this real symmetric matrix.
    embedded = [[0.0] * (2 * n) for _ in range(2 * n)]
    for row in range(n):
        for column in range(n):
            embedded[row][column] = gram[row][column].real
            embedded[row][column + n] = -gram[row][column].imag
            embedded[row + n][column] = gram[row][column].imag
            embedded[row + n][column + n] = gram[row][column].real
    eigenvalues = jacobi_symmetric_eigenvalues(embedded, epsilon)
    paired = [(max(0.0, eigenvalues[2 * k] + eigenvalues[2 * k + 1]) * 0.5)
              for k in range(n)]
    return [math.sqrt(value) for value in paired]


def column_inner(left: list[complex], right: list[complex]) -> complex:
    return sum(x.conjugate() * y for x, y in zip(left, right))


def column(matrix: list[list[complex]], index: int) -> list[complex]:
    return [row[index] for row in matrix]


def set_column(matrix: list[list[complex]], index: int, values: list[complex]):
    for row, value in zip(matrix, values):
        row[index] = value


def stable_jacobi_tangent(zeta: float) -> float:
    magnitude = abs(zeta)
    if magnitude > 1.0:
        reciprocal = 1.0 / magnitude
        tangent_magnitude = reciprocal / (
            1.0 + math.sqrt(1.0 + reciprocal * reciprocal))
    else:
        tangent_magnitude = 1.0 / (magnitude + math.sqrt(1.0 + zeta * zeta))
    return -tangent_magnitude if zeta < 0.0 else tangent_magnitude


def one_sided_jacobi(matrix: list[list[complex]], epsilon: float):
    m, n = len(matrix), len(matrix[0])
    assert m >= n and n > 0
    b = [row[:] for row in matrix]
    v = [[complex(row == col) for col in range(n)] for row in range(n)]
    tolerance = 4.0 * epsilon
    converged = False
    for _ in range(80):
        changed = False
        for left in range(n):
            for right in range(left + 1, n):
                x_col, y_col = column(b, left), column(b, right)
                scale = max((max(abs(value.real), abs(value.imag))
                             for value in x_col + y_col), default=0.0)
                if scale == 0.0:
                    continue
                x_scaled = [value / scale for value in x_col]
                y_scaled = [value / scale for value in y_col]
                alpha = sum(abs(value) ** 2 for value in x_scaled)
                beta = sum(abs(value) ** 2 for value in y_scaled)
                gamma = sum(x.conjugate() * y
                            for x, y in zip(x_scaled, y_scaled))
                gamma_magnitude = abs(gamma)
                if gamma_magnitude <= tolerance * math.sqrt(alpha * beta):
                    continue

                zeta = (beta - alpha) / (2.0 * gamma_magnitude)
                tangent = stable_jacobi_tangent(zeta)
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                remove_phase = (gamma / gamma_magnitude).conjugate()
                rephased_y = [value * remove_phase for value in y_col]
                set_column(b, left, [cosine * x - sine * y
                                     for x, y in zip(x_col, rephased_y)])
                set_column(b, right, [sine * x + cosine * y
                                      for x, y in zip(x_col, rephased_y)])
                v_x, v_y = column(v, left), column(v, right)
                rephased_v_y = [value * remove_phase for value in v_y]
                set_column(v, left, [cosine * x - sine * y
                                     for x, y in zip(v_x, rephased_v_y)])
                set_column(v, right, [sine * x + cosine * y
                                      for x, y in zip(v_x, rephased_v_y)])
                changed = True
        if not changed:
            converged = True
            break
    if not converged:
        raise AssertionError("one-sided complex Jacobi exceeded 80 sweeps")

    singular = [math.sqrt(sum(abs(value) ** 2 for value in column(b, col)))
                for col in range(n)]
    order = sorted(range(n), key=lambda index: singular[index], reverse=True)
    singular = [singular[index] for index in order]
    b = [[row[index] for index in order] for row in b]
    v = [[row[index] for index in order] for row in v]

    u = [[0j] * m for _ in range(m)]
    cutoff = singular[0] * tolerance * (m + n)
    for col in range(n):
        if singular[col] > cutoff:
            set_column(u, col, [value / singular[col] for value in column(b, col)])
        else:
            fill_orthogonal_column(u, col)
    for col in range(n, m):
        fill_orthogonal_column(u, col)
    vt = adjoint(v)
    return singular, u, vt


def fill_orthogonal_column(matrix: list[list[complex]], target: int):
    rows = len(matrix)
    best = None
    for axis in range(rows):
        candidate = [complex(row == axis) for row in range(rows)]
        for prior in range(target):
            basis = column(matrix, prior)
            coefficient = column_inner(basis, candidate)
            candidate = [value - basis[row] * coefficient
                         for row, value in enumerate(candidate)]
        norm = math.sqrt(sum(abs(value) ** 2 for value in candidate))
        if best is None or norm > best[0]:
            best = norm, candidate
    norm, candidate = best
    if norm <= 1.0e-14:
        raise AssertionError("could not complete a unitary left basis")
    set_column(matrix, target, [value / norm for value in candidate])


def unitary_error(matrix: list[list[complex]]) -> float:
    gram = matmul(adjoint(matrix), matrix)
    return max(abs(gram[row][column] - complex(row == column))
               for row in range(len(gram)) for column in range(len(gram)))


def verify_case(name: str, matrix: list[list[complex]], epsilon: float):
    m, n = len(matrix), len(matrix[0])
    singular, u, vt = one_sided_jacobi(matrix, epsilon)
    reconstructed = [[sum(u[row][k] * singular[k] * vt[k][column]
                          for k in range(n)) for column in range(n)]
                     for row in range(m)]
    scale = max(1.0, max(abs(value) for row in matrix for value in row))
    residual = max(abs(matrix[row][column] - reconstructed[row][column])
                   for row in range(m) for column in range(n)) / scale
    expected = independent_singular_values(matrix, EPS64)
    singular_error = max(abs(singular[k] - expected[k])
                         for k in range(n)) / max(1.0, expected[0])
    if residual > epsilon * 200.0 * max(m, n):
        raise AssertionError(f"{name}: reconstruction residual {residual:g}")
    if singular_error > epsilon * 200.0 * max(m, n):
        raise AssertionError(f"{name}: singular value error {singular_error:g}")
    if unitary_error(u) > epsilon * 200.0 * max(m, n):
        raise AssertionError(f"{name}: U is not unitary")
    if unitary_error(vt) > epsilon * 200.0 * max(m, n):
        raise AssertionError(f"{name}: V^H is not unitary")
    if any(singular[index] < singular[index + 1] for index in range(n - 1)):
        raise AssertionError(f"{name}: singular values are not descending")
    print(f"PASS {name}: m={m} n={n} residual={residual:.3g} "
          f"sigma-error={singular_error:.3g}")


def make_rank_deficient():
    left = [
        [1 + 1j, 2 - 1j],
        [2 - 1j, -1 + 2j],
        [1 - 2j, 1 + 1j],
        [-2 + 1j, 3 + 0j],
        [0.5 + 0.5j, -1 - 1j],
    ]
    right = [
        [1 + 0j, 1j, 2 - 1j, -1 + 2j],
        [1 - 1j, 2 + 0j, -1 + 1j, 0.5 - 0.5j],
    ]
    return matmul(left, right)


def main():
    rng = random.Random(92801)
    dense = [[complex(rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0))
              for _ in range(4)] for _ in range(7)]
    square = [[complex(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
               for _ in range(4)] for _ in range(4)]
    diagonal = [[complex(0.0, 0.0) for _ in range(3)] for _ in range(5)]
    diagonal[0][0] = 6.0 + 2.0j
    diagonal[1][1] = -1.0 + 4.0j
    diagonal[2][2] = 0.0 + 0.0j
    zero = [[0j, 0j] for _ in range(3)]
    near_limit = [[complex(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5))
                   for _ in range(16)] for _ in range(32)]
    single_column = [[complex(1.0 + row, -0.25 * row)] for row in range(7)]
    cases = (("dense-tall", dense),
             ("rank-deficient", make_rank_deficient()),
             ("square", square),
             ("complex-diagonal", diagonal),
             ("zero-matrix", zero),
             ("one-column", single_column),
             ("max-supported-shape", near_limit))
    for name, matrix in cases:
        verify_case(f"{name}-fp32-tolerance", matrix, EPS32)
        verify_case(f"{name}-fp64-tolerance", matrix, EPS64)


if __name__ == "__main__":
    main()
