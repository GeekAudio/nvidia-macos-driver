"""Compare native RTX values against an independent CPU formula and gradient."""
from itertools import product
import json
import math
import sys

n, c, h, w = 2, 2, 3, 4
count = n * c * h * w
alpha, beta, scale, power, k = 0.73, 0.31, 0.8 / 9, 0.63, 0.17
x = [0.19 + 0.071 * (i % 17) + 0.13 * (i // 12) for i in range(count)]
means = [-0.21 + 0.037 * (i % 9) - 0.08 * (i // 24) for i in range(count)]
old_y = [0.33 - 0.025 * (i % 8) for i in range(count)]
dy = [-0.18 + 0.047 * (i % 11) + 0.06 * (i // 12) for i in range(count)]
old_dx = [-0.12 + 0.019 * (i % 7) for i in range(count)]
old_dm = [0.16 - 0.013 * (i % 6) for i in range(count)]

def index(batch, channel, row, col):
    return ((batch * c + channel) * h + row) * w + col

neighbors = []
for batch, channel, row, col in product(range(n), range(c), range(h), range(w)):
    neighbors.append([index(batch, channel, y, z)
                      for y in range(max(0, row - 1), min(h, row + 2))
                      for z in range(max(0, col - 1), min(w, col + 2))])

def scale_outputs(values, averages):
    return [alpha * value * (k + scale * math.fsum(
            (values[j] - average) ** 2 for j in window)) ** (-power)
            for value, average, window in zip(values, averages, neighbors)]


def loss(values, averages):
    return math.fsum(value * derivative
                     for value, derivative in zip(scale_outputs(values, averages), dy))

def gradient(values, other, differentiate_x):
    delta = 1e-5
    result = []
    for i, saved in enumerate(values):
        values[i] = saved + delta
        plus = loss(values, other) if differentiate_x else loss(other, values)
        values[i] = saved - delta
        minus = loss(values, other) if differentiate_x else loss(other, values)
        values[i] = saved
        result.append((plus - minus) / (2 * delta))
    return result

expected = {
    'y': [a + beta * b for a, b in zip(scale_outputs(x, means), old_y)],
    'dx': [a + beta * b for a, b in zip(gradient(x, means, True), old_dx)],
    'dMeans': [a + beta * b for a, b in zip(gradient(means, x, False), old_dm)],
}
results = {}
for line in sys.stdin:
    if not line.startswith('DIVNORM_EXTENDED_RESULT '):
        continue
    fields = dict(item.split('=', 1) for item in line.split()[1:])
    for field in ('max_forward_scratch_error', 'max_inplace_error',
                  'max_nullable_dMeans_dx_error'):
        assert float(fields[field]) == 0, (fields['layout'], field)
    errors = {}
    for name, reference in expected.items():
        values = list(map(float, fields[name].split(',')))
        assert len(values) == count and all(map(math.isfinite, values))
        maximum = max(abs(value - ref) for value, ref in zip(values, reference))
        assert maximum < 2e-5, (fields['layout'], name, maximum)
        errors[name] = maximum
    results[fields['layout']] = errors
assert set(results) == {'stride_a', 'stride_b'}
print(json.dumps({'compared_values': len(results) * count * 3,
                  'comparison': 'Native RTX against independent finite differences for the equation derived from vendor PTX',
                  'max_absolute_error': results}, indent=2))
