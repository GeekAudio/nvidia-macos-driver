/*
 * CPU-only CTC recurrence fixture. It compares the forward/backward dynamic
 * program with exhaustive path enumeration on small batches. SOFTMAX follows
 * cuDNN's documented activation-gradient convention; NONE follows its
 * probability-input gradient convention.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_TIME = 5, MAX_BATCH = 3, MAX_ALPHABET = 4, MAX_STATES = 11 };
enum { CTC_NORM_NONE = 0, CTC_NORM_SOFTMAX = 1 };
enum { CTC_GRAD_ZERO_OOB = 0, CTC_GRAD_SKIP_OOB = 1 };

typedef struct enum_context {
  int time_length;
  int alphabet;
  const float *probabilities;
  int target_length;
  const int *target;
  int path[MAX_TIME];
  double total;
  double occupancy[MAX_TIME][MAX_ALPHABET];
} enum_context;

static void check_close(const char *name, float actual, float expected,
                        float tolerance) {
  if (isinf(expected)) {
    if (actual != expected) {
      fprintf(stderr, "%s: got %.9g, expected %.9g\n", name, actual,
              expected);
      exit(1);
    }
    return;
  }
  if (fabsf(actual - expected) > tolerance * (1.0f + fabsf(expected))) {
    fprintf(stderr, "%s: got %.9g, expected %.9g\n", name, actual,
            expected);
    exit(1);
  }
}

static float log_add(float left, float right) {
  if (isnan(left) || isnan(right))
    return NAN;
  if (isinf(left) && left < 0.0f)
    return right;
  if (isinf(right) && right < 0.0f)
    return left;
  const float maximum = fmaxf(left, right);
  return maximum + logf(expf(left - maximum) + expf(right - maximum));
}

static size_t tnc_index(int time, int batch, int label, int batch_size,
                        int alphabet) {
  return ((size_t)time * (size_t)batch_size + (size_t)batch) *
             (size_t)alphabet +
         (size_t)label;
}

static void make_probabilities(const float *input, int time_steps,
                               int batch_size, int alphabet, int normalization,
                               float *probabilities) {
  for (int time = 0; time < time_steps; ++time) {
    for (int batch = 0; batch < batch_size; ++batch) {
      if (normalization == CTC_NORM_NONE) {
        for (int label = 0; label < alphabet; ++label) {
          const size_t index =
              tnc_index(time, batch, label, batch_size, alphabet);
          probabilities[index] = input[index];
        }
        continue;
      }
      float maximum = -INFINITY;
      for (int label = 0; label < alphabet; ++label)
        maximum = fmaxf(maximum,
                        input[tnc_index(time, batch, label, batch_size,
                                        alphabet)]);
      double sum = 0.0;
      for (int label = 0; label < alphabet; ++label)
        sum += exp((double)input[tnc_index(time, batch, label, batch_size,
                                           alphabet)] -
                   maximum);
      for (int label = 0; label < alphabet; ++label) {
        const size_t index =
            tnc_index(time, batch, label, batch_size, alphabet);
        probabilities[index] =
            (float)(exp((double)input[index] - maximum) / sum);
      }
    }
  }
}

static void enumerate_paths_recursive(enum_context *context, int time,
                                      int previous_symbol, int output_length,
                                      int output_labels[MAX_TIME],
                                      double path_probability) {
  if (time == context->time_length) {
    if (output_length != context->target_length)
      return;
    for (int index = 0; index < output_length; ++index)
      if (output_labels[index] != context->target[index])
        return;
    context->total += path_probability;
    for (int step = 0; step < context->time_length; ++step)
      context->occupancy[step][context->path[step]] += path_probability;
    return;
  }

  for (int symbol = 0; symbol < context->alphabet; ++symbol) {
    int next_length = output_length;
    if (symbol != previous_symbol && symbol != 0)
      output_labels[next_length++] = symbol;
    context->path[time] = symbol;
    enumerate_paths_recursive(
        context, time + 1, symbol, next_length, output_labels,
        path_probability * context->probabilities[(size_t)time *
                                                      context->alphabet +
                                                  symbol]);
  }
}

static int minimum_time_for_target(const int *target, int target_length) {
  int repeated = 0;
  for (int index = 1; index < target_length; ++index)
    repeated += target[index] == target[index - 1];
  return target_length + repeated;
}

static void enumerated_reference(const float *probabilities, int time_steps,
                                 int batch_size, int alphabet, int batch,
                                 const int *target, int target_length,
                                 int input_length, int normalization,
                                 int gradient_mode, float *cost,
                                 float *gradient) {
  const int minimum_time = minimum_time_for_target(target, target_length);
  if (minimum_time > input_length) {
    *cost = INFINITY;
    if (gradient_mode == CTC_GRAD_ZERO_OOB)
      for (int time = 0; time < time_steps; ++time)
        for (int label = 0; label < alphabet; ++label)
          gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }
  if (input_length == 0) {
    *cost = 0.0f;
    for (int time = 0; time < time_steps; ++time)
      for (int label = 0; label < alphabet; ++label)
        gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }

  float sample_probabilities[MAX_TIME * MAX_ALPHABET];
  for (int time = 0; time < input_length; ++time)
    for (int label = 0; label < alphabet; ++label)
      sample_probabilities[(size_t)time * alphabet + label] =
          probabilities[tnc_index(time, batch, label, batch_size, alphabet)];
  enum_context context;
  memset(&context, 0, sizeof(context));
  context.time_length = input_length;
  context.alphabet = alphabet;
  context.probabilities = sample_probabilities;
  context.target_length = target_length;
  context.target = target;
  int collapsed[MAX_TIME] = {0};
  enumerate_paths_recursive(&context, 0, -1, 0, collapsed, 1.0);
  if (context.total == 0.0) {
    *cost = INFINITY;
    if (gradient_mode == CTC_GRAD_ZERO_OOB)
      for (int time = 0; time < time_steps; ++time)
        for (int label = 0; label < alphabet; ++label)
          gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }

  *cost = (float)-log(context.total);
  for (int time = 0; time < time_steps; ++time) {
    for (int label = 0; label < alphabet; ++label) {
      const size_t index = tnc_index(time, batch, label, batch_size, alphabet);
      if (time >= input_length) {
        gradient[index] = 0.0f;
        continue;
      }
      const double posterior = context.occupancy[time][label] / context.total;
      const double probability = probabilities[index];
      if (normalization == CTC_NORM_SOFTMAX)
        gradient[index] = (float)(probability - posterior);
      else if (posterior == 0.0)
        gradient[index] = 0.0f;
      else
        gradient[index] = (float)(-posterior / probability);
    }
  }
}

static void recurrence_candidate(const float *input, int time_steps,
                                 int batch_size, int alphabet, int batch,
                                 const int *target, int target_length,
                                 int input_length, int normalization,
                                 int gradient_mode, float *cost,
                                 float *gradient) {
  const int minimum_time = minimum_time_for_target(target, target_length);
  if (minimum_time > input_length) {
    *cost = INFINITY;
    if (gradient_mode == CTC_GRAD_ZERO_OOB)
      for (int time = 0; time < time_steps; ++time)
        for (int label = 0; label < alphabet; ++label)
          gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }
  if (input_length == 0) {
    *cost = 0.0f;
    for (int time = 0; time < time_steps; ++time)
      for (int label = 0; label < alphabet; ++label)
        gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }

  const int states = 2 * target_length + 1;
  float probabilities[MAX_TIME * MAX_BATCH * MAX_ALPHABET];
  make_probabilities(input, time_steps, batch_size, alphabet, normalization,
                     probabilities);
  float log_probability[MAX_TIME][MAX_ALPHABET];
  float alpha[MAX_TIME][MAX_STATES];
  float beta[2][MAX_STATES];
  for (int time = 0; time < time_steps; ++time) {
    for (int label = 0; label < alphabet; ++label) {
      const float value = probabilities[
          tnc_index(time, batch, label, batch_size, alphabet)];
      log_probability[time][label] = value == 0.0f ? -INFINITY : logf(value);
    }
    for (int state = 0; state < MAX_STATES; ++state)
      alpha[time][state] = -INFINITY;
  }
  alpha[0][0] = log_probability[0][0];
  if (target_length > 0)
    alpha[0][1] = log_probability[0][target[0]];
  for (int time = 1; time < input_length; ++time) {
    for (int state = 0; state < states; ++state) {
      const int symbol = (state & 1) ? target[state / 2] : 0;
      float predecessor = alpha[time - 1][state];
      if (state >= 1)
        predecessor = log_add(predecessor, alpha[time - 1][state - 1]);
      if (state >= 2 && symbol != 0 &&
          symbol != ((state - 2) & 1 ? target[(state - 2) / 2] : 0))
        predecessor = log_add(predecessor, alpha[time - 1][state - 2]);
      alpha[time][state] = log_probability[time][symbol] + predecessor;
    }
  }
  float likelihood = alpha[input_length - 1][states - 1];
  if (states > 1)
    likelihood = log_add(likelihood, alpha[input_length - 1][states - 2]);
  *cost = -likelihood;
  if (isinf(likelihood) && likelihood < 0.0f) {
    if (gradient_mode == CTC_GRAD_ZERO_OOB)
      for (int time = 0; time < time_steps; ++time)
        for (int label = 0; label < alphabet; ++label)
          gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
    return;
  }

  for (int state = 0; state < states; ++state)
    beta[0][state] = state + 2 >= states ? 0.0f : -INFINITY;
  int current = 0;
  int previous = 1;
  for (int time = input_length - 1; time >= 0; --time) {
    for (int label = 0; label < alphabet; ++label) {
      const size_t index = tnc_index(time, batch, label, batch_size, alphabet);
      if (time >= input_length) {
        gradient[index] = 0.0f;
      } else if (normalization == CTC_NORM_SOFTMAX) {
        gradient[index] = expf(log_probability[time][label]);
      } else {
        gradient[index] = 0.0f;
      }
    }
    for (int state = 0; state < states; ++state) {
      const int symbol = (state & 1) ? target[state / 2] : 0;
      const float posterior =
          expf(alpha[time][state] + beta[current][state] - likelihood);
      const size_t index =
          tnc_index(time, batch, symbol, batch_size, alphabet);
      if (normalization == CTC_NORM_SOFTMAX) {
        gradient[index] -= posterior;
      } else {
        const float probability = expf(log_probability[time][symbol]);
        gradient[index] -= posterior == 0.0f
                               ? 0.0f
                               : (probability > 0.0f
                                      ? posterior / probability
                                      : INFINITY);
      }
    }
    if (time == 0)
      break;
    for (int state = 0; state < states; ++state) {
      const int source = (state & 1) ? target[state / 2] : 0;
      float value = log_probability[time][source] + beta[current][state];
      if (state + 1 < states) {
        const int next = ((state + 1) & 1) ? target[(state + 1) / 2] : 0;
        value = log_add(value, log_probability[time][next] +
                                   beta[current][state + 1]);
      }
      if (state + 2 < states) {
        const int skip = ((state + 2) & 1) ? target[(state + 2) / 2] : 0;
        if (skip != 0 && skip != source)
          value = log_add(value, log_probability[time][skip] +
                                     beta[current][state + 2]);
      }
      beta[previous][state] = value;
    }
    const int temporary = current;
    current = previous;
    previous = temporary;
  }
  for (int time = input_length; time < time_steps; ++time)
    for (int label = 0; label < alphabet; ++label)
      gradient[tnc_index(time, batch, label, batch_size, alphabet)] = 0.0f;
}

static void compare_case(const char *name, const float *input, int time_steps,
                         int batch_size, int alphabet, const int *labels,
                         const int *label_lengths, const int *input_lengths,
                         int normalization, int gradient_mode) {
  float probabilities[MAX_TIME * MAX_BATCH * MAX_ALPHABET];
  float actual_costs[MAX_BATCH], expected_costs[MAX_BATCH];
  float actual_gradients[MAX_TIME * MAX_BATCH * MAX_ALPHABET];
  float expected_gradients[MAX_TIME * MAX_BATCH * MAX_ALPHABET];
  const size_t element_count =
      (size_t)time_steps * (size_t)batch_size * (size_t)alphabet;
  make_probabilities(input, time_steps, batch_size, alphabet, normalization,
                     probabilities);
  for (size_t index = 0; index < element_count; ++index) {
    actual_gradients[index] = 37.0f;
    expected_gradients[index] = 37.0f;
  }
  int label_offset = 0;
  for (int batch = 0; batch < batch_size; ++batch) {
    const int length = label_lengths[batch];
    enumerated_reference(probabilities, time_steps, batch_size, alphabet, batch,
                         labels + label_offset, length, input_lengths[batch],
                         normalization, gradient_mode, &expected_costs[batch],
                         expected_gradients);
    recurrence_candidate(input, time_steps, batch_size, alphabet, batch,
                         labels + label_offset, length, input_lengths[batch],
                         normalization, gradient_mode, &actual_costs[batch],
                         actual_gradients);
    label_offset += length;
  }
  for (int batch = 0; batch < batch_size; ++batch) {
    char label[64];
    snprintf(label, sizeof(label), "%s cost[%d]", name, batch);
    check_close(label, actual_costs[batch], expected_costs[batch], 2e-5f);
  }
  for (size_t index = 0; index < element_count; ++index) {
    char label[64];
    snprintf(label, sizeof(label), "%s gradient[%zu]", name, index);
    check_close(label, actual_gradients[index], expected_gradients[index],
                3e-5f);
  }
}

static float enumerated_cost_single(const float *input, int time_steps,
                                    int alphabet, const int *target,
                                    int target_length, int normalization) {
  float probabilities[MAX_TIME * MAX_ALPHABET];
  make_probabilities(input, time_steps, 1, alphabet, normalization,
                     probabilities);
  enum_context context;
  memset(&context, 0, sizeof(context));
  context.time_length = time_steps;
  context.alphabet = alphabet;
  context.probabilities = probabilities;
  context.target_length = target_length;
  context.target = target;
  int collapsed[MAX_TIME] = {0};
  enumerate_paths_recursive(&context, 0, -1, 0, collapsed, 1.0);
  return context.total > 0.0 ? (float)-log(context.total) : INFINITY;
}

static void test_softmax_finite_difference(void) {
  const int target[] = {1, 1};
  float logits[3 * 3] = {-0.7f, 0.5f, 0.2f, 0.1f, -0.4f, 0.9f,
                        0.6f, 0.3f, -0.5f};
  float probabilities[3 * 3];
  float expected_gradient[3 * 3];
  float expected_cost;
  make_probabilities(logits, 3, 1, 3, CTC_NORM_SOFTMAX, probabilities);
  enumerated_reference(probabilities, 3, 1, 3, 0, target, 2, 3,
                       CTC_NORM_SOFTMAX, CTC_GRAD_ZERO_OOB, &expected_cost,
                       expected_gradient);
  const float step = 1e-3f;
  for (int index = 0; index < 9; ++index) {
    float plus[9], minus[9];
    memcpy(plus, logits, sizeof(logits));
    memcpy(minus, logits, sizeof(logits));
    plus[index] += step;
    minus[index] -= step;
    const float numerical =
        (enumerated_cost_single(plus, 3, 3, target, 2, CTC_NORM_SOFTMAX) -
         enumerated_cost_single(minus, 3, 3, target, 2, CTC_NORM_SOFTMAX)) /
        (2.0f * step);
    check_close("softmax logits finite difference", expected_gradient[index],
                numerical, 2e-3f);
  }
}

static void test_zero_probability_class(void) {
  const float probabilities[] = {0.5f, 0.5f, 0.0f, 0.4f, 0.6f, 0.0f,
                                 0.7f, 0.3f, 0.0f};
  const int labels[] = {1};
  const int label_lengths[] = {1};
  const int input_lengths[] = {3};
  compare_case("NONE zero-probability class", probabilities, 3, 1, 3, labels,
               label_lengths, input_lengths, CTC_NORM_NONE,
               CTC_GRAD_ZERO_OOB);
}

#ifndef NVK_CTC_CPU_ORACLE_NO_MAIN
int main(void) {
  const float logits[] = {
      -0.8f, 0.4f, 0.2f,  0.3f, -0.5f, 0.9f,  0.6f, 0.1f, -0.3f,
      -0.2f, 0.8f, 0.0f,  0.4f, -0.7f, 0.3f,  0.1f, 0.2f, -0.4f,
      0.7f, -0.1f, 0.5f, -0.6f, 0.9f, 0.0f};
  const int labels[] = {1, 1, 2};
  const int label_lengths[] = {2, 1};
  const int input_lengths[] = {4, 2};
  float probabilities[4 * 2 * 3];
  make_probabilities(logits, 4, 2, 3, CTC_NORM_SOFTMAX, probabilities);
  compare_case("SOFTMAX TNC batch/repeated label", logits, 4, 2, 3, labels,
               label_lengths, input_lengths, CTC_NORM_SOFTMAX,
               CTC_GRAD_ZERO_OOB);
  compare_case("NONE probability batch/repeated label", probabilities, 4, 2,
               3, labels, label_lengths, input_lengths, CTC_NORM_NONE,
               CTC_GRAD_ZERO_OOB);
  test_softmax_finite_difference();
  test_zero_probability_class();

  const float oob_probs[] = {0.6f, 0.3f, 0.1f, 0.4f, 0.5f, 0.1f};
  const int repeated_labels[] = {1, 1};
  const int repeated_length[] = {2};
  const int two_steps[] = {2};
  compare_case("OOB zero gradients", oob_probs, 2, 1, 3, repeated_labels,
               repeated_length, two_steps, CTC_NORM_NONE, CTC_GRAD_ZERO_OOB);
  compare_case("OOB skipped gradients", oob_probs, 2, 1, 3, repeated_labels,
               repeated_length, two_steps, CTC_NORM_NONE, CTC_GRAD_SKIP_OOB);

  const float empty_logits[] = {-0.4f, 0.2f, 0.8f, 0.3f, -0.1f, 0.5f,
                                0.7f, 0.0f, -0.6f};
  const int no_labels[] = {0};
  const int empty_input_length[] = {3};
  compare_case("empty target", empty_logits, 3, 1, 3, no_labels,
               no_labels, empty_input_length, CTC_NORM_SOFTMAX,
               CTC_GRAD_ZERO_OOB);

  puts("CTC CPU oracle passed: path enumeration, TNC batches, repeated and empty labels, gradients, OOB modes");
  return 0;
}
#endif
