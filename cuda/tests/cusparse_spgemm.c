#include "cusparse_test_util.h"

static void run_case(bool fp64, bool device_scalars, bool beta_nonzero)
{
    const cudaDataType type = fp64 ? CUDA_R_64F : CUDA_R_32F;
    int32_t a_offsets[3], a_indices[3], c_offsets[3];
    int64_t b_offsets[4], b_indices[5], c_indices[5];
    const int32_t a_offsets_source[] = {0, 2, 3};
    const int32_t a_indices_source[] = {0, 2, 1};
    const int64_t b_offsets_source[] = {1, 3, 5, 6};
    const int64_t b_indices_source[] = {1, 3, 2, 4, 4};
    const int32_t c_offsets_source[] = {1, 4, 6};
    const int64_t c_indices_source[] = {1, 3, 4, 2, 4};
    const int32_t expected_offsets[] = {1, 4, 6};
    const int64_t expected_indices[] = {1, 3, 4, 2, 4};
    const double a_host[] = {1, 2, 3};
    const double b_host[] = {4, 5, 6, 7, 8};
    const double c_host[] = {1, 2, 3, 4, 5};
    const double expected_product_values[] = {6, 7.5, 24, 27, 31.5};
    const double expected_beta_values[] = {8, 11.5, 30, 35, 41.5};
    const int c_nnz = beta_nonzero ? 5 : 0;
    const size_t value_width = fp64 ? sizeof(double) : sizeof(float);
    float alpha_f = 1.5f, beta_f = beta_nonzero ? 2.0f : 0.0f;
    double alpha_d = 1.5, beta_d = beta_nonzero ? 2.0 : 0.0;
    void *alpha_device = NULL, *beta_device = NULL;

    for (int i = 0; i < 3; ++i) {
        write_index(a_offsets, i, false, a_offsets_source[i]);
        write_index(a_indices, i, false, a_indices_source[i]);
        write_index(c_offsets, i, false, c_offsets_source[i]);
    }
    for (int i = 0; i < 4; ++i)
        write_index(b_offsets, i, true, (int)b_offsets_source[i]);
    for (int i = 0; i < 5; ++i) {
        write_index(b_indices, i, true, (int)b_indices_source[i]);
        write_index(c_indices, i, true, (int)c_indices_source[i]);
    }

    void *a_values = malloc(3 * value_width);
    void *b_values = malloc(5 * value_width);
    void *c_values = malloc((size_t)(c_nnz ? c_nnz : 1) * value_width);
    CHECK(a_values && b_values && c_values);
    for (int i = 0; i < 3; ++i)
        write_scalar(a_values, i, fp64, a_host[i]);
    for (int i = 0; i < 5; ++i)
        write_scalar(b_values, i, fp64, b_host[i]);
    for (int i = 0; i < c_nnz; ++i)
        write_scalar(c_values, i, fp64, c_host[i]);

    void *d_a_offsets = upload(a_offsets, sizeof(a_offsets));
    void *d_a_indices = upload(a_indices, sizeof(a_indices));
    void *d_a_values = upload(a_values, 3 * value_width);
    void *d_b_offsets = upload(b_offsets, sizeof(b_offsets));
    void *d_b_indices = upload(b_indices, sizeof(b_indices));
    void *d_b_values = upload(b_values, 5 * value_width);
    void *d_c_offsets = NULL, *d_c_indices = NULL, *d_c_values = NULL;
    if (c_nnz) {
        d_c_offsets = upload(c_offsets, sizeof(c_offsets));
        d_c_indices = upload(c_indices, (size_t)c_nnz * sizeof(int64_t));
        d_c_values = upload(c_values, (size_t)c_nnz * value_width);
    }
    if (device_scalars) {
        void *alpha_source = malloc(value_width);
        void *beta_source = malloc(value_width);
        CHECK(alpha_source && beta_source);
        write_scalar(alpha_source, 0, fp64, 1.5);
        write_scalar(beta_source, 0, fp64, beta_nonzero ? 2.0 : 0.0);
        alpha_device = upload(alpha_source, value_width);
        beta_device = upload(beta_source, value_width);
        free(alpha_source);
        free(beta_source);
    }

    cusparseHandle_t handle = NULL;
    SPARSE(cusparseCreate(&handle));
    SPARSE(cusparseSetPointerMode(handle, device_scalars
        ? CUSPARSE_POINTER_MODE_DEVICE : CUSPARSE_POINTER_MODE_HOST));
    cudaStream_t stream = NULL;
    CUDA(cudaStreamCreate(&stream));
    SPARSE(cusparseSetStream(handle, stream));

    cusparseSpMatDescr_t a = NULL, b = NULL, c = NULL;
    SPARSE(cusparseCreateCsr(&a, 2, 3, 3, d_a_offsets, d_a_indices, d_a_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, type));
    SPARSE(cusparseCreateCsr(&b, 3, 4, 5, d_b_offsets, d_b_indices, d_b_values,
        CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ONE, type));
    SPARSE(cusparseCreateCsr(&c, 2, 4, c_nnz, d_c_offsets, d_c_indices, d_c_values,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ONE, type));
    cusparseSpGEMMDescr_t descriptor = NULL;
    SPARSE(cusparseSpGEMM_createDescr(&descriptor));

    const void *alpha = device_scalars ? alpha_device
        : (fp64 ? (const void *)&alpha_d : (const void *)&alpha_f);
    const void *beta = device_scalars ? beta_device
        : (fp64 ? (const void *)&beta_d : (const void *)&beta_f);
    size_t buffer_size1 = 0;
    cusparseStatus_t status = cusparseSpGEMM_workEstimation(handle,
        CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha, a, b, beta, c, type, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer_size1, NULL);
    CHECK(status == CUSPARSE_STATUS_NOT_SUPPORTED);

    SPARSE(cusparseSpGEMM_workEstimation(handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha, a, b, beta, c, type, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer_size1, NULL));
    CHECK(buffer_size1 >= sizeof(uint64_t));
    void *d_workspace1 = NULL;
    CUDA(cudaMalloc(&d_workspace1, buffer_size1));
    SPARSE(cusparseSpGEMM_workEstimation(handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        alpha, a, b, beta, c, type, CUSPARSE_SPGEMM_DEFAULT, descriptor,
        &buffer_size1, d_workspace1));

    size_t buffer_size2 = 0;
    SPARSE(cusparseSpGEMM_compute(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a, b, beta, c, type,
        CUSPARSE_SPGEMM_DEFAULT, descriptor, &buffer_size2, NULL));
    CHECK(buffer_size2 > 0);
    void *d_workspace2 = NULL;
    CUDA(cudaMalloc(&d_workspace2, buffer_size2));
    SPARSE(cusparseSpGEMM_compute(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a, b, beta, c, type,
        CUSPARSE_SPGEMM_DEFAULT, descriptor, &buffer_size2, d_workspace2));

    int64_t rows = 0, columns = 0, nnz = 0;
    SPARSE(cusparseSpMatGetSize(c, &rows, &columns, &nnz));
    if (rows != 2 || columns != 4 || nnz != 5) {
        fprintf(stderr, "SpGEMM C size: rows=%lld columns=%lld nnz=%lld, expected 2x4 nnz=5\n",
            (long long)rows, (long long)columns, (long long)nnz);
        exit(EXIT_FAILURE);
    }
    int64_t products = 0;
    SPARSE(cusparseSpGEMM_getNumProducts(descriptor, &products));
    CHECK(products == 5);

    void *d_output_offsets = NULL, *d_small_indices = NULL, *d_small_values = NULL;
    CUDA(cudaMalloc(&d_output_offsets, sizeof(expected_offsets)));
    CUDA(cudaMalloc(&d_small_indices, sizeof(int64_t)));
    CUDA(cudaMalloc(&d_small_values, value_width));
    SPARSE(cusparseCsrSetPointers(c, d_output_offsets, d_small_indices, d_small_values));
    status = cusparseSpGEMM_copy(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a, b, beta, c, type,
        CUSPARSE_SPGEMM_DEFAULT, descriptor);
    CHECK(status == CUSPARSE_STATUS_INVALID_VALUE);

    void *d_output_indices = NULL, *d_output_values = NULL;
    CUDA(cudaMalloc(&d_output_indices, 5 * sizeof(int64_t)));
    CUDA(cudaMalloc(&d_output_values, 5 * value_width));
    SPARSE(cusparseCsrSetPointers(c, d_output_offsets, d_output_indices, d_output_values));
    SPARSE(cusparseSpGEMM_copy(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a, b, beta, c, type,
        CUSPARSE_SPGEMM_DEFAULT, descriptor));
    CUDA(cudaStreamSynchronize(stream));

    int32_t actual_offsets[3];
    int64_t actual_indices[5];
    void *typed_values = malloc(5 * value_width);
    CHECK(typed_values != NULL);
    CUDA(cudaMemcpy(actual_offsets, d_output_offsets, sizeof(actual_offsets), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(actual_indices, d_output_indices, sizeof(actual_indices), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(typed_values, d_output_values, 5 * value_width, cudaMemcpyDeviceToHost));
    CHECK(memcmp(actual_offsets, expected_offsets, sizeof(actual_offsets)) == 0);
    CHECK(memcmp(actual_indices, expected_indices, sizeof(actual_indices)) == 0);
    for (int i = 0; i < 5; ++i) {
        const double actual = read_scalar(typed_values, i, fp64);
        const double expected = beta_nonzero ? expected_beta_values[i]
                                              : expected_product_values[i];
        CHECK(fabs(actual - expected) < 1e-5);
    }

    free(typed_values);
    free(a_values);
    free(b_values);
    free(c_values);
    CUDA(cudaFree(d_a_offsets)); CUDA(cudaFree(d_a_indices)); CUDA(cudaFree(d_a_values));
    CUDA(cudaFree(d_b_offsets)); CUDA(cudaFree(d_b_indices)); CUDA(cudaFree(d_b_values));
    if (c_nnz) {
        CUDA(cudaFree(d_c_offsets)); CUDA(cudaFree(d_c_indices)); CUDA(cudaFree(d_c_values));
    }
    CUDA(cudaFree(d_output_offsets)); CUDA(cudaFree(d_small_indices));
    CUDA(cudaFree(d_small_values)); CUDA(cudaFree(d_output_indices));
    CUDA(cudaFree(d_output_values));
    CUDA(cudaFree(d_workspace1)); CUDA(cudaFree(d_workspace2));
    if (device_scalars) {
        CUDA(cudaFree(alpha_device));
        CUDA(cudaFree(beta_device));
    }
    SPARSE(cusparseSpGEMM_destroyDescr(descriptor));
    SPARSE(cusparseDestroySpMat(a));
    SPARSE(cusparseDestroySpMat(b));
    SPARSE(cusparseDestroySpMat(c));
    SPARSE(cusparseDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
}

int main(void)
{
    run_case(false, false, false);
    run_case(true, true, true);
    puts("cuSPARSE CSR SpGEMM FP32/FP64 host/device scalar paths passed");
    return EXIT_SUCCESS;
}
