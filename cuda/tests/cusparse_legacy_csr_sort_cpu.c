#include <stdio.h>

static int compare_column(int left, int right)
{
    return left < right;
}

static void stable_reference(const int *row_offsets, int rows, int base,
                             const int *input_columns, const int *input_p,
                             int *output_columns, int *output_p)
{
    int nnz = row_offsets[rows] - base;
    for (int i = 0; i < nnz; ++i) {
        output_columns[i] = input_columns[i];
        output_p[i] = input_p[i];
    }
    for (int row = 0; row < rows; ++row) {
        int begin = row_offsets[row] - base;
        int end = row_offsets[row + 1] - base;
        for (int i = begin + 1; i < end; ++i) {
            int column = output_columns[i];
            int permutation = output_p[i];
            int j = i;
            while (j > begin && compare_column(column, output_columns[j - 1])) {
                output_columns[j] = output_columns[j - 1];
                output_p[j] = output_p[j - 1];
                --j;
            }
            output_columns[j] = column;
            output_p[j] = permutation;
        }
    }
}

static void rank_merge_pass(const int *row_offsets, int rows, int base,
                            const int *source_columns, const int *source_p,
                            int *destination_columns, int *destination_p,
                            int nnz, int width)
{
    for (int source_index = 0; source_index < nnz; ++source_index) {
        int low_row = 0;
        int high_row = rows + 1;
        int target = source_index + base;
        while (low_row < high_row) {
            int middle = low_row + (high_row - low_row) / 2;
            if (row_offsets[middle] <= target)
                low_row = middle + 1;
            else
                high_row = middle;
        }
        int row = low_row - 1;
        int row_begin = row_offsets[row] - base;
        int row_end = row_offsets[row + 1] - base;
        int local = source_index - row_begin;
        int pair_width = width * 2;
        int local_pair_begin = local & ~(pair_width - 1);
        int left_begin = row_begin + local_pair_begin;
        int left_end = left_begin + width < row_end ? left_begin + width : row_end;
        int right_begin = left_end;
        int right_end = left_begin + pair_width < row_end
            ? left_begin + pair_width : row_end;
        int destination_index;
        if (source_index < right_begin || right_begin == right_end) {
            int low = right_begin;
            int high = right_end;
            while (low < high) {
                int middle = low + (high - low) / 2;
                if (compare_column(source_columns[middle], source_columns[source_index]))
                    low = middle + 1;
                else
                    high = middle;
            }
            destination_index = left_begin + (source_index - left_begin) +
                                (low - right_begin);
        } else {
            int low = left_begin;
            int high = left_end;
            while (low < high) {
                int middle = low + (high - low) / 2;
                if (!compare_column(source_columns[source_index], source_columns[middle]))
                    low = middle + 1;
                else
                    high = middle;
            }
            destination_index = left_begin + (source_index - right_begin) +
                                (low - left_begin);
        }
        destination_columns[destination_index] = source_columns[source_index];
        destination_p[destination_index] = source_p[source_index];
    }
}

static void rank_merge_sort(const int *row_offsets, int rows, int base,
                            const int *input_columns, const int *input_p,
                            int *output_columns, int *output_p, int nnz)
{
    int original_columns[128], original_p[128];
    int temporary_columns[128], temporary_p[128];
    for (int i = 0; i < nnz; ++i) {
        original_columns[i] = input_columns[i];
        original_p[i] = input_p[i];
    }
    int *source_columns = original_columns;
    int *source_p = original_p;
    int *destination_columns = temporary_columns;
    int *destination_p = temporary_p;
    for (int width = 1; width < nnz; width *= 2) {
        rank_merge_pass(row_offsets, rows, base, source_columns, source_p,
                        destination_columns, destination_p, nnz, width);
        int *swap = source_columns;
        source_columns = destination_columns;
        destination_columns = swap;
        swap = source_p;
        source_p = destination_p;
        destination_p = swap;
    }
    for (int i = 0; i < nnz; ++i) {
        output_columns[i] = source_columns[i];
        output_p[i] = source_p[i];
    }
}

static int same(const int *actual, const int *expected, int count, const char *name)
{
    for (int i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s[%d]: expected %d, got %d\n", name, i,
                    expected[i], actual[i]);
            return 0;
        }
    }
    return 1;
}

static int test_case(const int *row_offsets, int rows, int base,
                     const int *columns, const int *permutation, int nnz)
{
    int rank_columns[128], rank_p[128], reference_columns[128], reference_p[128];
    rank_merge_sort(row_offsets, rows, base, columns, permutation,
                    rank_columns, rank_p, nnz);
    stable_reference(row_offsets, rows, base, columns, permutation,
                     reference_columns, reference_p);
    return same(rank_columns, reference_columns, nnz, "rank-merge columns") &&
           same(rank_p, reference_p, nnz, "rank-merge permutation");
}

int main(void)
{
    enum { ROWS = 5, CAPACITY = 128 };
    const int zero_offsets[ROWS + 1] = {0, 3, 3, 6, 7, 9};
    const int zero_columns[9] = {2, 1, 1, 5, 0, 2, 4, 3, 3};
    const int expected_columns[9] = {1, 1, 2, 0, 2, 5, 4, 3, 3};
    const int expected_p[9] = {1, 2, 0, 4, 5, 3, 6, 7, 8};
    int identity[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    int sorted_columns[128], sorted_p[128];
    rank_merge_sort(zero_offsets, ROWS, 0, zero_columns, identity,
                    sorted_columns, sorted_p, 9);
    if (!same(sorted_columns, expected_columns, 9, "known CSR columns") ||
        !same(sorted_p, expected_p, 9, "known CSR permutation"))
        return 1;

    int one_offsets[ROWS + 1];
    int one_columns[9];
    int one_p[9];
    for (int i = 0; i <= ROWS; ++i)
        one_offsets[i] = zero_offsets[i] + 1;
    for (int i = 0; i < 9; ++i) {
        one_columns[i] = zero_columns[i] + 1;
        one_p[i] = identity[i] + 100;
    }
    if (!test_case(one_offsets, ROWS, 1, one_columns, one_p, 9))
        return 1;

    unsigned int seed = 0xC0FFEEu;
    int row_counts[ROWS], row_offsets[ROWS + 1];
    int columns[CAPACITY], permutation[CAPACITY];
    for (int nnz = 0; nnz <= CAPACITY; ++nnz) {
        for (int row = 0; row < ROWS; ++row)
            row_counts[row] = 0;
        for (int i = 0; i < nnz; ++i) {
            seed = seed * 1664525u + 1013904223u;
            ++row_counts[(seed >> 8) % ROWS];
        }
        for (int base = 0; base <= 1; ++base) {
            row_offsets[0] = base;
            for (int row = 0; row < ROWS; ++row)
                row_offsets[row + 1] = row_offsets[row] + row_counts[row];
            int position = 0;
            for (int row = 0; row < ROWS; ++row) {
                for (int i = 0; i < row_counts[row]; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    columns[position] = (int)((seed >> 8) % 15u) - 7 + base;
                    permutation[position] = 1000 + position * 3;
                    ++position;
                }
            }
            if (!test_case(row_offsets, ROWS, base, columns, permutation, nnz))
                return 1;
        }
    }
    puts("cuSPARSE CSR stable-sort CPU oracle passed");
    return 0;
}
