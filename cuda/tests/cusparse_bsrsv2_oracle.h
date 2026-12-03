#ifndef NVK_CUSPARSE_BSRSV2_ORACLE_H
#define NVK_CUSPARSE_BSRSV2_ORACLE_H

typedef struct {
  int mb;
  int nnzb;
  int block_dim;
  int index_base;
  int direction;
  int operation;
  int fill_mode;
  int diag_type;
  const int *row_offsets;
  const int *column_indices;
  const double *block_values;
  const double *rhs;
  double alpha;
  double *solution;
  int structural_pivot;
  int numerical_pivot;
} nvk_bsrsv2_cpu_problem;

/* Independent CPU BSR triangular solve with dense diagonal-block LU. */
int nvk_cusparse_bsrsv2_cpu_oracle(nvk_bsrsv2_cpu_problem *problem);

#endif
