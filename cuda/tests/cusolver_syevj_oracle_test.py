#!/usr/bin/env python3
"""CPU-only oracle for the syevj residual, sweep, ordering, and batch rules."""

import math


def frobenius(values):
    return math.hypot(*(abs(value) for value in values))


def jacobi(matrix, tolerance, max_sweeps, sort=True):
    a = [row[:] for row in matrix]
    n = len(a)
    vectors = [[complex(row == column) for column in range(n)]
               for row in range(n)]
    norm_a = frobenius(value for row in a for value in row)
    residual = frobenius(value for row in range(n) for column in range(row + 1, n)
                         for value in (a[row][column], a[column][row]))
    sweeps = 0

    for sweep in range(max_sweeps):
        for p in range(n):
            for q in range(p + 1, n):
                app = a[p][p].real
                aqq = a[q][q].real
                apq = a[p][q]
                magnitude = abs(apq)
                scale = max(abs(app), abs(aqq), magnitude)
                if not magnitude or not scale:
                    continue
                scaled_magnitude = magnitude / scale
                tau = ((aqq / scale) - (app / scale)) / (2.0 * scaled_magnitude)
                abs_tau = abs(tau)
                sign = -1.0 if math.copysign(1.0, tau) < 0 else 1.0
                if abs_tau > 1.0:
                    reciprocal = 1.0 / abs_tau
                    tangent = sign * reciprocal / (1.0 + math.sqrt(1.0 + reciprocal**2))
                else:
                    tangent = sign / (abs_tau + math.sqrt(1.0 + abs_tau**2))
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = tangent * cosine
                phase = apq / magnitude
                for row in range(n):
                    if row in (p, q):
                        continue
                    akp, akq = a[row][p], a[row][q]
                    new_kp = cosine * akp - sine * phase.conjugate() * akq
                    new_kq = sine * phase * akp + cosine * akq
                    a[row][p], a[p][row] = new_kp, new_kp.conjugate()
                    a[row][q], a[q][row] = new_kq, new_kq.conjugate()
                a[p][p] = complex(app - tangent * magnitude, 0.0)
                a[q][q] = complex(aqq + tangent * magnitude, 0.0)
                a[p][q] = a[q][p] = 0j
                for row in range(n):
                    vp, vq = vectors[row][p], vectors[row][q]
                    vectors[row][p] = cosine * vp - sine * phase.conjugate() * vq
                    vectors[row][q] = sine * phase * vp + cosine * vq
        sweeps = sweep + 1
        residual = frobenius(value for row in range(n) for column in range(row + 1, n)
                             for value in (a[row][column], a[column][row]))
        relative = residual / norm_a if norm_a else 0.0
        if relative <= tolerance:
            break

    eigenvalues = [a[index][index].real for index in range(n)]
    if sort:
        order = sorted(range(n), key=eigenvalues.__getitem__)
        eigenvalues = [eigenvalues[index] for index in order]
        vectors = [[row[index] for index in order] for row in vectors]
    relative = residual / norm_a if norm_a else 0.0
    return eigenvalues, vectors, residual, sweeps, 0 if relative <= tolerance else n + 1


def assert_close(actual, expected, relative, label):
    scale = max(1e-300, abs(expected))
    if abs(actual - expected) > relative * scale:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def check_residual_and_reconstruction(scale):
    base = [[complex(5.0, 0), complex(1.0, 2.0), complex(-0.7, 0.4)],
            [complex(1.0, -2.0), complex(3.0, 0), complex(0.8, -0.5)],
            [complex(-0.7, -0.4), complex(0.8, 0.5), complex(4.0, 0)]]
    source = [[value * scale for value in row] for row in base]
    tolerance = 5e-15
    values, vectors, residual, sweeps, info = jacobi(source, tolerance, 100)
    if info != 0 or sweeps < 1:
        raise AssertionError(f"scaled {scale:g}: info={info}, sweeps={sweeps}")
    if any(values[index] > values[index + 1] for index in range(len(values) - 1)):
        raise AssertionError("single syevj must sort eigenvalues")
    norm_a = frobenius(value for row in source for value in row)
    if residual / norm_a > tolerance:
        raise AssertionError("reported Frobenius residual violates tolerance")
    for row in range(3):
        for column in range(3):
            reconstructed = sum(vectors[row][k] * values[k] *
                                vectors[column][k].conjugate() for k in range(3))
            assert_close(reconstructed, source[row][column], 2e-13,
                         f"reconstruction ({row},{column}) at {scale:g}")


def main():
    for scale in (1e-120, 1e120):
        check_residual_and_reconstruction(scale)

    hard = [[complex(3.0), complex(2.0), complex(1.0)],
            [complex(2.0), complex(4.0), complex(2.0)],
            [complex(1.0), complex(2.0), complex(5.0)]]
    _, _, _, sweeps, info = jacobi(hard, 1e-30, 1)
    if sweeps != 1 or info != 4:
        raise AssertionError(f"max-sweep nonconvergence contract: {sweeps=} {info=}")
    _, _, residual, sweeps, info = jacobi(hard, 0.0, 0)
    if sweeps != 0 or residual == 0.0 or info != 4:
        raise AssertionError(f"zero-sweep limit contract: {sweeps=} {info=}")
    _, _, residual, sweeps, info = jacobi(
        [[complex(2.0), 0j], [0j, complex(3.0)]], 0.0, 0)
    if sweeps != 0 or residual != 0.0 or info != 0:
        raise AssertionError("already diagonal matrix should converge with zero sweeps")

    unsorted = [[complex(4.0), complex(1.0)],
                [complex(1.0), complex(1.0)]]
    sorted_values, *_ = jacobi(unsorted, 1e-14, 20, sort=True)
    unsorted_values, *_ = jacobi(unsorted, 1e-14, 20, sort=False)
    if sorted_values[0] > sorted_values[1] or unsorted_values[0] < unsorted_values[1]:
        raise AssertionError("sortEig flag did not control batched ordering")

    batch = [hard, [[complex(2.0), complex(0.25)],
                    [complex(0.25), complex(6.0)]]]
    results = [jacobi(matrix, 1e-30, 1) for matrix in batch]
    infos = [result[4] for result in results]
    if infos != [4, 0]:
        raise AssertionError(f"batched results/info must be per-matrix: {infos}")
    print("PASS CPU syevj oracle: scale, residual, vectors, sweep limit, sort, batch info")


if __name__ == "__main__":
    main()
