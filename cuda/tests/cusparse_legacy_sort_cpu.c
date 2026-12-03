#include <stdio.h>

typedef struct {
    int row;
    int col;
    int map;
} Entry;

static int key_before(const Entry *left, const Entry *right, int by_column)
{
    int left_major = by_column ? left->col : left->row;
    int right_major = by_column ? right->col : right->row;
    int left_minor = by_column ? left->row : left->col;
    int right_minor = by_column ? right->row : right->col;
    return left_major < right_major ||
           (left_major == right_major && left_minor < right_minor);
}

static void stable_insertion_sort(Entry *entries, size_t count, int by_column)
{
    for (size_t i = 1; i < count; ++i) {
        Entry current = entries[i];
        size_t j = i;
        while (j > 0 && key_before(&current, &entries[j - 1], by_column)) {
            entries[j] = entries[j - 1];
            --j;
        }
        entries[j] = current;
    }
}

static void rank_merge_pass(const Entry *source, Entry *destination, size_t count,
                            size_t width, int by_column)
{
    size_t pair_width = width * 2;
    for (size_t i = 0; i < count; ++i) {
        size_t left_begin = (i / pair_width) * pair_width;
        size_t left_end = left_begin + width < count ? left_begin + width : count;
        size_t right_begin = left_end;
        size_t right_end = left_begin + pair_width < count ? left_begin + pair_width : count;
        size_t destination_index;
        if (i < right_begin || right_begin == right_end) {
            size_t low = right_begin;
            size_t high = right_end;
            while (low < high) {
                size_t middle = low + (high - low) / 2;
                if (key_before(&source[middle], &source[i], by_column))
                    low = middle + 1;
                else
                    high = middle;
            }
            destination_index = left_begin + (i - left_begin) + (low - right_begin);
        } else {
            size_t low = left_begin;
            size_t high = left_end;
            while (low < high) {
                size_t middle = low + (high - low) / 2;
                if (!key_before(&source[i], &source[middle], by_column))
                    low = middle + 1;
                else
                    high = middle;
            }
            destination_index = left_begin + (i - right_begin) + (low - left_begin);
        }
        destination[destination_index] = source[i];
    }
}

static void device_merge_sort_model(const Entry *input, Entry *output, size_t count,
                                    int by_column)
{
    Entry temporary[128];
    Entry original[128];
    for (size_t i = 0; i < count; ++i)
        original[i] = input[i];
    const Entry *source = original;
    Entry *destination = temporary;
    for (size_t width = 1; width < count; width *= 2) {
        rank_merge_pass(source, destination, count, width, by_column);
        if (destination == temporary) {
            source = temporary;
            destination = original;
        } else {
            source = original;
            destination = temporary;
        }
    }
    for (size_t i = 0; i < count; ++i)
        output[i] = source[i];
}

static int verify(const Entry *actual, const Entry *expected, size_t count,
                  const char *order)
{
    for (size_t i = 0; i < count; ++i) {
        if (actual[i].row != expected[i].row || actual[i].col != expected[i].col ||
            actual[i].map != expected[i].map) {
            fprintf(stderr, "%s sort mismatch at %zu: (%d,%d,%d) != (%d,%d,%d)\n",
                    order, i, actual[i].row, actual[i].col, actual[i].map,
                    expected[i].row, expected[i].col, expected[i].map);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    const Entry input[] = {
        {2, 1, 40}, {-1, 7, 41}, {2, -3, 42}, {0, -2, 43}, {-1, 3, 44}, {2, 1, 45}
    };
    const Entry expected_rows[] = {
        {-1, 3, 44}, {-1, 7, 41}, {0, -2, 43}, {2, -3, 42}, {2, 1, 40}, {2, 1, 45}
    };
    const Entry expected_columns[] = {
        {2, -3, 42}, {0, -2, 43}, {2, 1, 40}, {2, 1, 45}, {-1, 3, 44}, {-1, 7, 41}
    };
    Entry rows[sizeof(input) / sizeof(input[0])];
    Entry columns[sizeof(input) / sizeof(input[0])];
    for (size_t i = 0; i < sizeof(input) / sizeof(input[0]); ++i)
        rows[i] = columns[i] = input[i];
    stable_insertion_sort(rows, sizeof(rows) / sizeof(rows[0]), 0);
    stable_insertion_sort(columns, sizeof(columns) / sizeof(columns[0]), 1);
    if (!verify(rows, expected_rows, sizeof(rows) / sizeof(rows[0]), "row") ||
        !verify(columns, expected_columns, sizeof(columns) / sizeof(columns[0]), "column"))
        return 1;

    Entry random_input[128];
    Entry rank_result[128];
    Entry reference[128];
    unsigned int seed = 0xC0FFEEu;
    for (size_t count = 0; count <= 128; ++count) {
        if (count > 0) {
            size_t i = count - 1;
            seed = seed * 1664525u + 1013904223u;
            random_input[i].row = (int)((seed >> 8) % 11u) - 5;
            seed = seed * 1664525u + 1013904223u;
            random_input[i].col = (int)((seed >> 8) % 13u) - 6;
            random_input[i].map = (int)(1000 + i * 3);
        }
        for (int by_column = 0; by_column <= 1; ++by_column) {
            for (size_t i = 0; i < count; ++i)
                reference[i] = random_input[i];
            stable_insertion_sort(reference, count, by_column);
            device_merge_sort_model(random_input, rank_result, count, by_column);
            if (!verify(rank_result, reference, count,
                        by_column ? "rank-merge column" : "rank-merge row"))
                return 1;
        }
    }
    puts("cuSPARSE COO stable-sort CPU oracle passed");
    return 0;
}
