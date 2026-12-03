#include "cusparse_bsrsv2_oracle.h"

#include <math.h>
#include <stdio.h>

static int check_vector(const char *name, const double *actual,
                        const double *expected, int count)
{
  for (int i = 0; i < count; ++i) {
    if (fabs(actual[i] - expected[i]) > 1e-12) {
      fprintf(stderr, "%s[%d]=%.17g expected %.17g\n", name, i,
              actual[i], expected[i]);
      return 0;
    }
  }
  return 1;
}

int main(void)
{
  /* Base-one lower BSR: both diagonal blocks are dense 2x2 matrices.
     The first block has a zero leading diagonal and forces an LU row swap. */
  const int rows[] = {1, 2, 4};
  const int columns[] = {1, 1, 2};
  const double values[] = {
      0, 2, 1, 3,  /* D00 = [[0,2],[1,3]] */
      1, 2, 3, 4,  /* L10 includes both triangular halves */
      2, 1, 0, 3   /* D11 = [[2,1],[0,3]] */
  };
  const double rhs[] = {-4, -5, 1, 4};
  const double expected[] = {2, -4, 1, 6};
  double solution[4] = {0};
  nvk_bsrsv2_cpu_problem problem = {
      .mb = 2, .nnzb = 3, .block_dim = 2, .index_base = 1,
      .direction = 0, .operation = 0, .fill_mode = 0, .diag_type = 0,
      .row_offsets = rows, .column_indices = columns,
      .block_values = values, .rhs = rhs, .alpha = 2.0,
      .solution = solution
  };
  if (!nvk_cusparse_bsrsv2_cpu_oracle(&problem) ||
      problem.structural_pivot != -1 || problem.numerical_pivot != -1 ||
      !check_vector("dense base-one solve", solution, expected, 4))
    return 1;

  /* Missing diagonal blocks are identity under UNIT, including blockDim=2. */
  const int unit_rows[] = {0, 0, 1};
  const int unit_columns[] = {0};
  const double unit_values[] = {1, 2, 3, 4};
  const double unit_rhs[] = {1, 2, 3, 4};
  const double unit_expected[] = {1, 2, -2, -7};
  double unit_solution[4] = {0};
  problem = (nvk_bsrsv2_cpu_problem){
      .mb = 2, .nnzb = 1, .block_dim = 2, .index_base = 0,
      .direction = 0, .operation = 0, .fill_mode = 0, .diag_type = 1,
      .row_offsets = unit_rows, .column_indices = unit_columns,
      .block_values = unit_values, .rhs = unit_rhs, .alpha = 1.0,
      .solution = unit_solution
  };
  if (!nvk_cusparse_bsrsv2_cpu_oracle(&problem) ||
      problem.structural_pivot != -1 || problem.numerical_pivot != -1 ||
      !check_vector("unit missing diagonal", unit_solution, unit_expected, 4))
    return 1;

  problem.diag_type = 0;
  if (!nvk_cusparse_bsrsv2_cpu_oracle(&problem) ||
      problem.structural_pivot != 0) {
    fputs("missing non-unit diagonal block did not report base-zero pivot\n",
          stderr);
    return 1;
  }

  /* A dense singular diagonal block reports a scalar numeric pivot after LU. */
  const int singular_rows[] = {1, 2};
  const int singular_columns[] = {1};
  const double singular_values[] = {1, 2, 2, 4};
  const double singular_rhs[] = {3, 6};
  double singular_solution[2] = {0};
  problem = (nvk_bsrsv2_cpu_problem){
      .mb = 1, .nnzb = 1, .block_dim = 2, .index_base = 1,
      .direction = 0, .operation = 0, .fill_mode = 0, .diag_type = 0,
      .row_offsets = singular_rows, .column_indices = singular_columns,
      .block_values = singular_values, .rhs = singular_rhs, .alpha = 1.0,
      .solution = singular_solution
  };
  if (!nvk_cusparse_bsrsv2_cpu_oracle(&problem) ||
      problem.structural_pivot != -1 || problem.numerical_pivot != 2) {
    fputs("dense singular diagonal block did not report pivot 2\n", stderr);
    return 1;
  }

  puts("cuSPARSE BSRsv2 dense-block CPU oracle: PASS");
  return 0;
}
