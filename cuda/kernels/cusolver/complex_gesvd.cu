#include "complex_gesvd_abi.h"

#define NVK_DEVICE static __attribute__((device, always_inline)) inline

template <typename R> struct nvk_complex_value {
  R real;
  R imag;
};

NVK_DEVICE float nvk_complex_abs_real(float value) {
  return __builtin_fabsf(value);
}
NVK_DEVICE double nvk_complex_abs_real(double value) {
  return __builtin_fabs(value);
}
NVK_DEVICE float nvk_complex_sqrt(float value) {
  return __builtin_sqrtf(value);
}
NVK_DEVICE double nvk_complex_sqrt(double value) {
  return __builtin_sqrt(value);
}
NVK_DEVICE float nvk_complex_epsilon(float) {
  return 1.1920928955078125e-7f;
}
NVK_DEVICE double nvk_complex_epsilon(double) {
  return 2.2204460492503131e-16;
}

template <typename R>
NVK_DEVICE R nvk_complex_max(R left, R right) {
  return left > right ? left : right;
}

template <typename R>
NVK_DEVICE nvk_complex_value<R> nvk_complex_add(
    nvk_complex_value<R> left, nvk_complex_value<R> right) {
  return {left.real + right.real, left.imag + right.imag};
}

template <typename R>
NVK_DEVICE nvk_complex_value<R> nvk_complex_sub(
    nvk_complex_value<R> left, nvk_complex_value<R> right) {
  return {left.real - right.real, left.imag - right.imag};
}

template <typename R>
NVK_DEVICE nvk_complex_value<R> nvk_complex_mul(
    nvk_complex_value<R> left, nvk_complex_value<R> right) {
  return {left.real * right.real - left.imag * right.imag,
          left.real * right.imag + left.imag * right.real};
}

template <typename R>
NVK_DEVICE nvk_complex_value<R> nvk_complex_conj(
    nvk_complex_value<R> value) {
  return {value.real, -value.imag};
}

template <typename R>
NVK_DEVICE nvk_complex_value<R> nvk_complex_scale(
    nvk_complex_value<R> value, R scale) {
  return {value.real * scale, value.imag * scale};
}

template <typename R>
NVK_DEVICE R nvk_complex_abs_squared(nvk_complex_value<R> value) {
  return value.real * value.real + value.imag * value.imag;
}

template <typename R>
NVK_DEVICE R nvk_complex_component_max(nvk_complex_value<R> value) {
  return nvk_complex_max(nvk_complex_abs_real(value.real),
                         nvk_complex_abs_real(value.imag));
}

template <typename R>
NVK_DEVICE R nvk_complex_jacobi_tangent(R zeta) {
  const R magnitude = nvk_complex_abs_real(zeta);
  R tangent_magnitude;
  if (magnitude > R(1)) {
    const R reciprocal = R(1) / magnitude;
    tangent_magnitude =
        reciprocal /
        (R(1) + nvk_complex_sqrt(R(1) + reciprocal * reciprocal));
  } else {
    tangent_magnitude =
        R(1) / (magnitude + nvk_complex_sqrt(R(1) + zeta * zeta));
  }
  return zeta < R(0) ? -tangent_magnitude : tangent_magnitude;
}

template <typename R>
NVK_DEVICE R nvk_complex_magnitude(nvk_complex_value<R> value) {
  return nvk_complex_sqrt(nvk_complex_abs_squared(value));
}

template <typename R>
NVK_DEVICE R nvk_complex_column_norm(const nvk_complex_value<R> *matrix,
                                     uint32_t rows, uint32_t leading_dimension,
                                     uint32_t column) {
  R scale = R(0);
  for (uint32_t row = 0; row < rows; ++row)
    scale = nvk_complex_max(
        scale, nvk_complex_component_max(
                   matrix[row + (uint64_t)column * leading_dimension]));
  if (scale == R(0))
    return R(0);
  R norm_squared = R(0);
  for (uint32_t row = 0; row < rows; ++row) {
    const nvk_complex_value<R> value =
        matrix[row + (uint64_t)column * leading_dimension];
    const R real = value.real / scale;
    const R imag = value.imag / scale;
    norm_squared += real * real + imag * imag;
  }
  return scale * nvk_complex_sqrt(norm_squared);
}

template <typename R>
NVK_DEVICE void nvk_complex_fill_orthogonal_column(
    nvk_complex_value<R> *u, uint32_t rows, uint32_t leading_dimension,
    uint32_t column) {
  R best_norm_squared = R(-1);
  uint32_t best_axis = 0;
  for (uint32_t axis = 0; axis < rows; ++axis) {
    R norm_squared = R(1);
    for (uint32_t prior = 0; prior < column; ++prior) {
      const nvk_complex_value<R> component =
          u[axis + (uint64_t)prior * leading_dimension];
      norm_squared -= nvk_complex_abs_squared(component);
    }
    if (norm_squared > best_norm_squared) {
      best_norm_squared = norm_squared;
      best_axis = axis;
    }
  }

  for (uint32_t row = 0; row < rows; ++row)
    u[row + (uint64_t)column * leading_dimension] =
        {row == best_axis ? R(1) : R(0), R(0)};
  for (uint32_t prior = 0; prior < column; ++prior) {
    const nvk_complex_value<R> coefficient = nvk_complex_conj(
        u[best_axis + (uint64_t)prior * leading_dimension]);
    for (uint32_t row = 0; row < rows; ++row) {
      const uint64_t target = row + (uint64_t)column * leading_dimension;
      const uint64_t basis = row + (uint64_t)prior * leading_dimension;
      u[target] = nvk_complex_sub(u[target],
                                  nvk_complex_mul(u[basis], coefficient));
    }
  }
  const R norm = nvk_complex_column_norm(u, rows, leading_dimension, column);
  if (norm != R(0)) {
    const R reciprocal = R(1) / norm;
    for (uint32_t row = 0; row < rows; ++row) {
      const uint64_t target = row + (uint64_t)column * leading_dimension;
      u[target] = nvk_complex_scale(u[target], reciprocal);
    }
  }
}

template <typename R>
NVK_DEVICE void nvk_cusolver_complex_gesvd(
    const nvk_cusolver_complex_gesvd_params &params) {
  if (blockIdx.x != 0 ||
      blockDim.x != NVK_CUSOLVER_COMPLEX_GESVD_THREADS || threadIdx.x != 0)
    return;

  typedef nvk_complex_value<R> complex_value;
  complex_value *a = (complex_value *)params.a;
  R *singular_values = (R *)params.s;
  complex_value *u = (complex_value *)params.u;
  complex_value *vt = (complex_value *)params.vt;
  complex_value *work = (complex_value *)params.work;
  R *rwork = (R *)params.rwork;
  int32_t *info = (int32_t *)params.info;
  const uint32_t m = params.m;
  const uint32_t n = params.n;
  const uint64_t matrix_elements = (uint64_t)m * n;
  complex_value *b = work;
  complex_value *v = work;
  if (matrix_elements != 0)
    v += matrix_elements;

  *info = 0;

  for (uint32_t column = 0; column < n; ++column) {
    for (uint32_t row = 0; row < m; ++row)
      b[row + (uint64_t)column * m] =
          a[row + (uint64_t)column * params.lda];
    for (uint32_t row = 0; row < n; ++row)
      v[row + (uint64_t)column * n] =
          {row == column ? R(1) : R(0), R(0)};
  }

  const R tolerance = R(4) * nvk_complex_epsilon(R(0));
  bool converged = false;
  for (uint32_t sweep = 0;
       sweep < NVK_CUSOLVER_COMPLEX_GESVD_MAX_SWEEPS; ++sweep) {
    bool changed = false;
    for (uint32_t left = 0; left < n; ++left) {
      for (uint32_t right = left + 1; right < n; ++right) {
        R scale = R(0);
        for (uint32_t row = 0; row < m; ++row) {
          scale = nvk_complex_max(
              scale, nvk_complex_component_max(
                         b[row + (uint64_t)left * m]));
          scale = nvk_complex_max(
              scale, nvk_complex_component_max(
                         b[row + (uint64_t)right * m]));
        }
        if (scale == R(0))
          continue;

        R alpha = R(0);
        R beta = R(0);
        complex_value gamma = {R(0), R(0)};
        for (uint32_t row = 0; row < m; ++row) {
          const complex_value x_value = b[row + (uint64_t)left * m];
          const complex_value y_value = b[row + (uint64_t)right * m];
          const complex_value x = {x_value.real / scale,
                                   x_value.imag / scale};
          const complex_value y = {y_value.real / scale,
                                   y_value.imag / scale};
          alpha += nvk_complex_abs_squared(x);
          beta += nvk_complex_abs_squared(y);
          gamma = nvk_complex_add(
              gamma, nvk_complex_mul(nvk_complex_conj(x), y));
        }
        const R gamma_magnitude = nvk_complex_magnitude(gamma);
        if (gamma_magnitude <=
            tolerance * nvk_complex_sqrt(alpha * beta))
          continue;

        const R zeta = (beta - alpha) / (R(2) * gamma_magnitude);
        const R tangent = nvk_complex_jacobi_tangent(zeta);
        const R cosine = R(1) /
                         nvk_complex_sqrt(R(1) + tangent * tangent);
        const R sine = cosine * tangent;
        const complex_value phase =
            nvk_complex_scale(gamma, R(1) / gamma_magnitude);
        const complex_value remove_phase = nvk_complex_conj(phase);

        for (uint32_t row = 0; row < m; ++row) {
          const uint64_t left_index = row + (uint64_t)left * m;
          const uint64_t right_index = row + (uint64_t)right * m;
          const complex_value x = b[left_index];
          const complex_value y = nvk_complex_mul(b[right_index], remove_phase);
          b[left_index] = nvk_complex_sub(nvk_complex_scale(x, cosine),
                                          nvk_complex_scale(y, sine));
          b[right_index] = nvk_complex_add(nvk_complex_scale(x, sine),
                                           nvk_complex_scale(y, cosine));
        }
        for (uint32_t row = 0; row < n; ++row) {
          const uint64_t left_index = row + (uint64_t)left * n;
          const uint64_t right_index = row + (uint64_t)right * n;
          const complex_value x = v[left_index];
          const complex_value y = nvk_complex_mul(v[right_index], remove_phase);
          v[left_index] = nvk_complex_sub(nvk_complex_scale(x, cosine),
                                          nvk_complex_scale(y, sine));
          v[right_index] = nvk_complex_add(nvk_complex_scale(x, sine),
                                           nvk_complex_scale(y, cosine));
        }
        changed = true;
      }
    }
    if (!changed) {
      converged = true;
      break;
    }
  }

  for (uint32_t column = 0; column < n; ++column)
    singular_values[column] = nvk_complex_column_norm(b, m, m, column);

  for (uint32_t left = 0; left < n; ++left) {
    uint32_t best = left;
    for (uint32_t right = left + 1; right < n; ++right) {
      if (singular_values[right] > singular_values[best])
        best = right;
    }
    if (best != left) {
      const R value = singular_values[left];
      singular_values[left] = singular_values[best];
      singular_values[best] = value;
      for (uint32_t row = 0; row < m; ++row) {
        const uint64_t left_index = row + (uint64_t)left * m;
        const uint64_t right_index = row + (uint64_t)best * m;
        const R left_real = b[left_index].real;
        const R left_imag = b[left_index].imag;
        b[left_index].real = b[right_index].real;
        b[left_index].imag = b[right_index].imag;
        b[right_index].real = left_real;
        b[right_index].imag = left_imag;
      }
      for (uint32_t row = 0; row < n; ++row) {
        const uint64_t left_index = row + (uint64_t)left * n;
        const uint64_t right_index = row + (uint64_t)best * n;
        const R left_real = v[left_index].real;
        const R left_imag = v[left_index].imag;
        v[left_index].real = v[right_index].real;
        v[left_index].imag = v[right_index].imag;
        v[right_index].real = left_real;
        v[right_index].imag = left_imag;
      }
    }
  }

  if (params.jobu == 'A' || params.jobu == 'S' || params.jobu == 'O') {
    complex_value *out_u = params.jobu == 'O' ? a : u;
    const uint32_t ldu = params.jobu == 'O' ? params.lda : params.ldu;
    const uint32_t columns = params.jobu == 'A' ? m : n;
    const R zero_cutoff = n ? singular_values[0] * tolerance * R(m + n)
                            : R(0);
    for (uint32_t column = 0; column < n; ++column) {
      if (singular_values[column] <= zero_cutoff) {
        nvk_complex_fill_orthogonal_column(out_u, m, ldu, column);
      } else {
        const R singular = singular_values[column];
        for (uint32_t row = 0; row < m; ++row) {
          const complex_value value = b[row + (uint64_t)column * m];
          out_u[row + (uint64_t)column * ldu] =
              {value.real / singular, value.imag / singular};
        }
      }
    }
    for (uint32_t column = n; column < columns; ++column)
      nvk_complex_fill_orthogonal_column(out_u, m, ldu, column);
  }

  if (params.jobvt == 'A' || params.jobvt == 'S' || params.jobvt == 'O') {
    complex_value *out_vt = params.jobvt == 'O' ? a : vt;
    const uint32_t ldvt = params.jobvt == 'O' ? params.lda : params.ldvt;
    for (uint32_t column = 0; column < n; ++column) {
      for (uint32_t row = 0; row < n; ++row) {
        const complex_value value = v[column + (uint64_t)row * n];
        out_vt[row + (uint64_t)column * ldvt] = nvk_complex_conj(value);
      }
    }
  }

  if (params.jobu == 'N' && params.jobvt == 'N') {
    for (uint32_t column = 0; column < n; ++column) {
      for (uint32_t row = 0; row < m; ++row)
        a[row + (uint64_t)column * params.lda] = {R(0), R(0)};
    }
  }

  if (!converged) {
    int32_t unresolved_columns = 0;
    for (uint32_t left = 0; left + 1 < n; ++left) {
      R largest_residual = R(0);
      R largest_scale = R(0);
      bool unresolved = false;
      for (uint32_t right = left + 1; right < n; ++right) {
        R scale = R(0);
        for (uint32_t row = 0; row < m; ++row) {
          scale = nvk_complex_max(
              scale, nvk_complex_component_max(b[row + (uint64_t)left * m]));
          scale = nvk_complex_max(
              scale, nvk_complex_component_max(b[row + (uint64_t)right * m]));
        }
        if (scale == R(0))
          continue;
        R alpha = R(0);
        R beta = R(0);
        complex_value gamma = {R(0), R(0)};
        for (uint32_t row = 0; row < m; ++row) {
          const complex_value x_value = b[row + (uint64_t)left * m];
          const complex_value y_value = b[row + (uint64_t)right * m];
          const complex_value x = {x_value.real / scale,
                                   x_value.imag / scale};
          const complex_value y = {y_value.real / scale,
                                   y_value.imag / scale};
          alpha += nvk_complex_abs_squared(x);
          beta += nvk_complex_abs_squared(y);
          gamma = nvk_complex_add(
              gamma, nvk_complex_mul(nvk_complex_conj(x), y));
        }
        const R residual = nvk_complex_magnitude(gamma);
        if (residual > largest_residual) {
          largest_residual = residual;
          largest_scale = scale;
        }
        if (residual > tolerance * nvk_complex_sqrt(alpha * beta))
          unresolved = true;
      }
      /* This is the Jacobi Gram off-diagonal residual, not a bidiagonal
       * superdiagonal. The vendor rwork convention cannot be reproduced by
       * this one-sided Jacobi path; the API doc calls out this limitation. */
      if (rwork)
        rwork[left] = largest_residual * largest_scale * largest_scale;
      if (unresolved)
        ++unresolved_columns;
    }
    *info = unresolved_columns;
  }
}

extern "C" __global__ void nvk_cusolver_cgesvd(
    nvk_cusolver_complex_gesvd_params params) {
  nvk_cusolver_complex_gesvd<float>(params);
}

extern "C" __global__ void nvk_cusolver_zgesvd(
    nvk_cusolver_complex_gesvd_params params) {
  nvk_cusolver_complex_gesvd<double>(params);
}
