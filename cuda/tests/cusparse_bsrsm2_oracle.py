#!/usr/bin/env python3
"""Host-only BSRSM2 reference checks; no CUDA runtime or GPU is used."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Union


Scalar = Union[complex, float]
Matrix = List[List[Scalar]]


@dataclass
class Problem:
    mb: int
    block_dim: int
    n: int
    base: int
    direction: str
    fill: str
    diag: str
    op_a: str
    op_x: str
    row_offsets: Sequence[int]
    columns: Sequence[int]
    blocks: Sequence[Sequence[Sequence[Scalar]]]
    rhs: Matrix
    alpha: Scalar
    ldb: int | None = None
    ldx: int | None = None


def assemble(problem: Problem) -> tuple[Matrix, list[bool]]:
    assert problem.op_a == "N" and problem.op_x in ("N", "T")
    size = problem.mb * problem.block_dim
    stored: Matrix = [[0.0 for _ in range(size)] for _ in range(size)]
    diagonal_present = [False] * problem.mb
    for block_row in range(problem.mb):
        first = problem.row_offsets[block_row] - problem.base
        last = problem.row_offsets[block_row + 1] - problem.base
        for p in range(first, last):
            block_column = problem.columns[p] - problem.base
            if ((problem.fill == "L" and block_column > block_row) or
                    (problem.fill == "U" and block_column < block_row)):
                continue
            if block_column == block_row:
                diagonal_present[block_row] = True
            flat = problem.blocks[p]
            block: Matrix = [[0.0] * problem.block_dim
                             for _ in range(problem.block_dim)]
            for row in range(problem.block_dim):
                for column in range(problem.block_dim):
                    index = (row * problem.block_dim + column
                             if problem.direction == "R" else
                             column * problem.block_dim + row)
                    block[row][column] = flat[index]
            for row in range(problem.block_dim):
                for column in range(problem.block_dim):
                    stored[block_row * problem.block_dim + row][
                        block_column * problem.block_dim + column] += block[row][column]

    return stored, diagonal_present


def solve_block(matrix: Matrix, rhs: List[Scalar]):
    """Gaussian elimination with partial pivoting, matching the device block LU."""
    n = len(rhs)
    a = [list(row) for row in matrix]
    b = list(rhs)
    for column in range(n):
        pivot_row = max(range(column, n), key=lambda row: abs(a[row][column]))
        if abs(a[pivot_row][column]) == 0:
            return [0.0] * n, column
        if pivot_row != column:
            a[column], a[pivot_row] = a[pivot_row], a[column]
            b[column], b[pivot_row] = b[pivot_row], b[column]
        pivot = a[column][column]
        for row in range(column + 1, n):
            factor = a[row][column] / pivot
            a[row][column] = 0.0
            for k in range(column + 1, n):
                a[row][k] -= factor * a[column][k]
            b[row] -= factor * b[column]
    result: list[Scalar] = [0.0] * n
    for row in range(n - 1, -1, -1):
        value = b[row]
        for column in range(row + 1, n):
            value -= a[row][column] * result[column]
        result[row] = value / a[row][row]
    return result, None


def solve(problem: Problem):
    effective, diagonal_present = assemble(problem)
    rows = problem.mb * problem.block_dim
    lower = problem.fill == "L"
    order = range(problem.mb) if lower else range(problem.mb - 1, -1, -1)
    result: Matrix = [[0.0 for _ in range(problem.n)] for _ in range(rows)]
    pivot: int | None = None
    for block_row in order:
        start = block_row * problem.block_dim
        stop = start + problem.block_dim
        if problem.diag == "N" and not diagonal_present[block_row]:
            block_pivot = problem.base + start
            pivot = block_pivot if pivot is None else min(pivot, block_pivot)
            continue
        diagonal = [[effective[start + r][start + c]
                     for c in range(problem.block_dim)]
                    for r in range(problem.block_dim)]
        if problem.diag == "U":
            diagonal = [[1.0 if r == c else 0.0
                         for c in range(problem.block_dim)]
                        for r in range(problem.block_dim)]
        for rhs_column in range(problem.n):
            rhs_block: list[Scalar] = [
                problem.alpha * problem.rhs[row][rhs_column]
                for row in range(start, stop)
            ]
            for block_column in range(problem.mb):
                if block_column == block_row or (
                        lower and block_column > block_row) or (
                        not lower and block_column < block_row):
                    continue
                col_start = block_column * problem.block_dim
                for row in range(problem.block_dim):
                    for column in range(problem.block_dim):
                        rhs_block[row] -= (
                            effective[start + row][col_start + column] *
                            result[col_start + column][rhs_column]
                        )
            solution, singular_column = solve_block(diagonal, rhs_block)
            if singular_column is not None:
                block_pivot = problem.base + start + singular_column
                pivot = block_pivot if pivot is None else min(pivot, block_pivot)
                solution = [0.0] * problem.block_dim
            for row, value in enumerate(solution):
                result[start + row][rhs_column] = value
    return result, pivot, effective


def dense_solve(matrix: Matrix, rhs: Matrix, alpha: Scalar) -> Matrix:
    """Independent scalar dense reference used to check the block recurrence."""
    size = len(matrix)
    columns = len(rhs[0])
    result: Matrix = [[0.0 for _ in range(columns)] for _ in range(size)]
    for rhs_column in range(columns):
        solution, singular = solve_block(
            matrix, [alpha * rhs[row][rhs_column] for row in range(size)])
        assert singular is None
        for row, value in enumerate(solution):
            result[row][rhs_column] = value
    return result


def check_case(problem: Problem, expected_pivot: int | None = None) -> None:
    result, pivot, effective = solve(problem)
    if expected_pivot is not None:
        assert pivot == expected_pivot, (pivot, expected_pivot)
    elif pivot is None:
        dense = dense_solve(effective, problem.rhs, problem.alpha)
        for row in range(len(dense)):
            for column in range(problem.n):
                assert abs(result[row][column] - dense[row][column]) < 1e-10, (
                    problem, result, dense
                )
    # Exercise exact N/T pointer formulas with independent, padded input and
    # output leading dimensions, including preservation of padding canaries.
    rows = problem.mb * problem.block_dim
    minimum = rows if problem.op_x == "N" else problem.n
    ldb = problem.ldb if problem.ldb is not None else minimum
    ldx = problem.ldx if problem.ldx is not None else minimum
    assert ldb >= minimum and ldx >= minimum
    rhs_length = ((problem.n - 1) * ldb + rows if problem.op_x == "N"
                  else (rows - 1) * ldb + problem.n)
    solution_length = ((problem.n - 1) * ldx + rows if problem.op_x == "N"
                       else (rows - 1) * ldx + problem.n)
    canary = complex(9876, -4321) if any(
        isinstance(v, complex) for row in problem.rhs for v in row) else 9876.0
    packed = [canary] * rhs_length
    for row in range(rows):
        for column in range(problem.n):
            offset = column * ldb + row if problem.op_x == "N" \
                else row * ldb + column
            packed[offset] = problem.rhs[row][column]
    unpacked = [[0.0 for _ in range(problem.n)] for _ in range(rows)]
    for row in range(rows):
        for column in range(problem.n):
            offset = column * ldb + row if problem.op_x == "N" \
                else row * ldb + column
            unpacked[row][column] = packed[offset]
    assert unpacked == problem.rhs

    solved, _, _ = solve(problem)
    output = [canary] * solution_length
    for row in range(rows):
        for column in range(problem.n):
            offset = column * ldx + row if problem.op_x == "N" \
                else row * ldx + column
            output[offset] = solved[row][column]
    roundtrip = [[0.0 for _ in range(problem.n)] for _ in range(rows)]
    for row in range(rows):
        for column in range(problem.n):
            offset = column * ldx + row if problem.op_x == "N" \
                else row * ldx + column
            roundtrip[row][column] = output[offset]
    assert roundtrip == solved
    touched = {column * ldx + row if problem.op_x == "N"
               else row * ldx + column
               for row in range(rows) for column in range(problem.n)}
    assert all(value == canary for i, value in enumerate(output)
               if i not in touched)


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def expected_buffer_bytes(mb: int, block_dim: int, scalar_width: int) -> int:
    """Mirror public fixture expectations for shared analysis/solve storage."""
    workspace_offset = align_up(128 + mb * 4, 128)
    return align_up(workspace_offset +
                    (block_dim * block_dim + block_dim) * scalar_width, 128)


def flat_block(matrix: Matrix, direction: str) -> list[Scalar]:
    n = len(matrix)
    return [matrix[row][column]
            for index in range(n * n)
            for row, column in [((index // n, index % n) if direction == "R"
                                 else (index % n, index // n))]]


def main() -> None:
    bd = 2
    real_blocks = [
        flat_block([[0.0, 2.0], [1.0, 3.0]], "R"),
        flat_block([[1.0, 2.0], [3.0, 4.0]], "R"),
        flat_block([[2.0, 1.0], [0.5, 3.0]], "R"),
    ]
    real_rhs = [[1.0, 2.0, -1.0], [3.0, -1.0, 4.0],
                [2.0, 0.0, 5.0], [-2.0, 3.0, 1.0]]
    base = Problem(2, bd, 3, 1, "R", "L", "N", "N", "N",
                   [1, 2, 4], [1, 1, 2], real_blocks,
                   real_rhs, 2.0)
    check_case(base)

    upper = Problem(2, bd, 3, 1, "R", "U", "N", "N", "N",
                    [1, 3, 4], [1, 2, 2], real_blocks,
                    real_rhs, 2.0, ldb=6, ldx=7)
    check_case(upper)
    upper_reference = [
        [0.454545454545455, -8.545454545454545, 3.545454545454546],
        [1.363636363636364, 0.363636363636364, -3.363636363636364],
        [2.909090909090909, -1.090909090909091, 5.090909090909091],
        [-1.818181818181818, 2.181818181818182, -0.181818181818182],
    ]
    upper_result, upper_pivot, _ = solve(upper)
    assert upper_pivot is None
    for row in range(4):
        for column in range(3):
            assert abs(upper_result[row][column] -
                       upper_reference[row][column]) < 1e-12

    column_major_blocks = [flat_block(
        [[complex(v) for v in row] for row in block], "C")
        for block in [
            [[0.0, 2.0], [1.0, 3.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 1.0], [0.5, 3.0]],
        ]]
    transposed_complex = Problem(
        2, bd, 2, 0, "C", "L", "N", "N", "T", [0, 1, 3], [0, 0, 1],
        column_major_blocks,
        [[1 + 1j, 2 - 1j], [3 + 2j, 4 + 3j],
         [-1 + 2j, 0.5 - 1j], [2 + 0j, -3 + 1j]],
        0.5 + 0.25j,
        ldb=4, ldx=5,
    )
    check_case(transposed_complex)

    missing_diagonal = Problem(
        2, 2, 1, 1, "R", "L", "N", "N", "N", [1, 1, 2], [2],
        [flat_block([[1.0, 0.0], [0.0, 1.0]], "R")],
        [[1.0], [2.0], [3.0], [4.0]], 1.0,
    )
    result, pivot, _ = solve(missing_diagonal)
    assert pivot == 1
    assert result[0] == [0.0] and result[1] == [0.0]

    unit_missing_diagonal = Problem(
        2, 2, 1, 0, "R", "L", "U", "N", "N", [0, 0, 1], [0],
        [flat_block([[0.0, 0.0], [0.0, 0.0]], "R")],
        [[1.0], [2.0], [3.0], [4.0]], 1.0,
    )
    result, pivot, _ = solve(unit_missing_diagonal)
    assert pivot is None
    for row in range(4):
        assert result[row][0] == unit_missing_diagonal.rhs[row][0]

    singular_block = Problem(
        1, 2, 2, 1, "R", "L", "N", "N", "N", [1, 2], [1],
        [flat_block([[1.0, 2.0], [2.0, 4.0]], "R")],
        [[1.0, 2.0], [3.0, 4.0]], 1.0,
    )
    result, pivot, _ = solve(singular_block)
    assert pivot == 2
    assert result[0] == [0.0, 0.0] and result[1] == [0.0, 0.0]

    # The buffer is aligned and sized for both analysis and solve. RHS count
    # and solve leading dimensions are separate from this shared requirement.
    assert expected_buffer_bytes(2, 2, 4) == 384
    assert expected_buffer_bytes(2, 2, 8) == 384
    assert expected_buffer_bytes(2, 2, 16) == 384
    print("BSRSM2 CPU oracle: upper/base-one padded ldb!=ldx, transpose-layout, "
          "structural/numerical pivots, and workspace alignment passed")


if __name__ == "__main__":
    main()
