#!/usr/bin/env python3
"""Independent complex BSR block-LU oracle for the cuSPARSE BSRsv2 fixture."""

from __future__ import annotations

from dataclasses import dataclass


Block = list[list[complex]]


@dataclass
class Problem:
    mb: int
    block_dim: int
    index_base: int
    row_offsets: list[int]
    column_indices: list[int]
    blocks: list[Block]
    fill: str
    operation: str


def effective_value(problem: Problem, block: Block, row: int, column: int) -> complex:
    if problem.operation == "N":
        return block[row][column]
    value = block[column][row]
    return value.conjugate() if problem.operation == "H" else value


def block_matvec(problem: Problem, vector: list[complex]) -> list[complex]:
    n = problem.block_dim
    result = [0j] * (problem.mb * n)
    for stored_row in range(problem.mb):
        first = problem.row_offsets[stored_row] - problem.index_base
        last = problem.row_offsets[stored_row + 1] - problem.index_base
        for block_index in range(first, last):
            stored_column = problem.column_indices[block_index] - problem.index_base
            for row in range(n):
                for column in range(n):
                    if problem.operation == "N":
                        out_row, in_column = stored_row * n + row, stored_column * n + column
                    else:
                        out_row, in_column = stored_column * n + row, stored_row * n + column
                    result[out_row] += effective_value(
                        problem, problem.blocks[block_index], row, column
                    ) * vector[in_column]
    return result


def dense_lu_solve(matrix: Block, rhs: list[complex]) -> tuple[list[complex] | None, int | None]:
    n = len(rhs)
    a = [row[:] for row in matrix]
    b = rhs[:]
    for pivot_column in range(n):
        pivot_row = max(range(pivot_column, n), key=lambda row: abs(a[row][pivot_column]))
        if a[pivot_row][pivot_column] == 0j:
            return None, pivot_column
        if pivot_row != pivot_column:
            a[pivot_row], a[pivot_column] = a[pivot_column], a[pivot_row]
            b[pivot_row], b[pivot_column] = b[pivot_column], b[pivot_row]
        for row in range(pivot_column + 1, n):
            factor = a[row][pivot_column] / a[pivot_column][pivot_column]
            a[row][pivot_column] = 0j
            for column in range(pivot_column + 1, n):
                a[row][column] -= factor * a[pivot_column][column]
            b[row] -= factor * b[pivot_column]
    x = [0j] * n
    for row in range(n - 1, -1, -1):
        value = b[row] - sum(a[row][column] * x[column] for column in range(row + 1, n))
        x[row] = value / a[row][row]
    return x, None


def solve_bsr(problem: Problem, rhs: list[complex], alpha: complex) -> tuple[list[complex], int | None]:
    n = problem.block_dim
    transpose = problem.operation != "N"
    lower = (problem.fill == "lower") != transpose
    solution = [0j] * (problem.mb * n)
    numerical_pivot: int | None = None
    for step in range(problem.mb):
        block_row = step if lower else problem.mb - 1 - step
        block_rhs = [alpha * rhs[block_row * n + row] for row in range(n)]

        for stored_row in range(problem.mb):
            first = problem.row_offsets[stored_row] - problem.index_base
            last = problem.row_offsets[stored_row + 1] - problem.index_base
            for block_index in range(first, last):
                stored_column = problem.column_indices[block_index] - problem.index_base
                effective_row = stored_column if transpose else stored_row
                effective_column = stored_row if transpose else stored_column
                if effective_row != block_row or effective_column == block_row:
                    continue
                if lower and effective_column > block_row:
                    continue
                if not lower and effective_column < block_row:
                    continue
                for row in range(n):
                    for column in range(n):
                        block_rhs[row] -= effective_value(
                            problem, problem.blocks[block_index], row, column
                        ) * solution[effective_column * n + column]

        diagonal = [[0j] * n for _ in range(n)]
        has_diagonal = False
        first = problem.row_offsets[block_row] - problem.index_base
        last = problem.row_offsets[block_row + 1] - problem.index_base
        for block_index in range(first, last):
            if problem.column_indices[block_index] - problem.index_base != block_row:
                continue
            has_diagonal = True
            for row in range(n):
                for column in range(n):
                    diagonal[row][column] += effective_value(
                        problem, problem.blocks[block_index], row, column
                    )
        if not has_diagonal:
            raise AssertionError("oracle fixture expects a non-unit diagonal block")
        local_solution, local_pivot = dense_lu_solve(diagonal, block_rhs)
        if local_pivot is not None:
            pivot = problem.index_base + block_row * n + local_pivot
            numerical_pivot = pivot if numerical_pivot is None else min(numerical_pivot, pivot)
            continue
        solution[block_row * n : (block_row + 1) * n] = local_solution or []
    return solution, numerical_pivot


def assert_close(actual: list[complex], expected: list[complex], label: str) -> None:
    for index, (got, want) in enumerate(zip(actual, expected)):
        if abs(got - want) > 1e-11:
            raise AssertionError(f"{label}[{index}]={got!r}, expected {want!r}")


def matrix(rows: list[list[tuple[float, float]]]) -> Block:
    return [[complex(real, imag) for real, imag in row] for row in rows]


def main() -> None:
    diagonal_0 = matrix([[(0, 0), (2, 1)], [(1, -1), (3, 0.5)]])
    lower_10 = matrix([[(1, 1), (2, -1)], [(3, 0.5), (4, -2)]])
    diagonal_1 = matrix([[(2, -1), (1, 2)], [(0.5, -0.25), (3, 1)]])
    x = [complex(1, 2), complex(-1, 0.5), complex(0.5, -1), complex(2, 1)]

    c_problem = Problem(2, 2, 1, [1, 2, 4], [1, 1, 2],
                        [diagonal_0, lower_10, diagonal_1], "lower", "N")
    c_rhs = block_matvec(c_problem, x)
    c_alpha = complex(1.25, -0.5)
    c_solution, c_pivot = solve_bsr(c_problem, c_rhs, c_alpha)
    assert c_pivot is None
    assert_close(c_solution, [c_alpha * value for value in x], "C lower N")

    upper_01 = matrix([[(0.5, 1), (1, -2)], [(2, 0.25), (-1, 1.5)]])
    z_problem = Problem(2, 2, 0, [0, 2, 3], [0, 1, 1],
                        [diagonal_0, upper_01, diagonal_1], "upper", "H")
    z_rhs = block_matvec(z_problem, x)
    z_alpha = complex(-0.75, 1.125)
    z_solution, z_pivot = solve_bsr(z_problem, z_rhs, z_alpha)
    assert z_pivot is None
    assert_close(z_solution, [z_alpha * value for value in x], "Z upper H")

    singular = matrix([[(1, 1), (2, 0)], [(2, 2), (4, 0)]])
    singular_problem = Problem(1, 2, 1, [1, 2], [1], [singular], "lower", "N")
    singular_solution, pivot = solve_bsr(singular_problem, [1 + 2j, 3 - 1j], 1 + 0j)
    assert pivot == 2, f"expected base-one complex numeric pivot 2, got {pivot}"
    assert len(singular_solution) == 2

    print("C32 lower/N solution:", " ".join(f"({v.real:.12g},{v.imag:.12g})" for v in c_solution))
    print("C32 lower/N RHS:", " ".join(f"({v.real:.12g},{v.imag:.12g})" for v in c_rhs))
    print("C64 upper/H solution:", " ".join(f"({v.real:.12g},{v.imag:.12g})" for v in z_solution))
    print("C64 upper/H RHS:", " ".join(f"({v.real:.12g},{v.imag:.12g})" for v in z_rhs))
    print("complex dense LU numeric pivot:", pivot)
    print("cuSPARSE BSRsv2 complex Python oracle: PASS")


if __name__ == "__main__":
    main()
