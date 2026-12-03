#!/usr/bin/env python3
"""Host-only oracle for the FP32 NCHW polyphase backward-data identity."""

from math import ceil


def off4(a, b, c, d, B, C, D):
    return ((a * B + b) * C + c) * D + d


def run_case(n, c, k, h, w, r, s, sh, sw, ph, pw, seed):
    dh = (h + 2 * ph - r) // sh + 1
    dw = (w + 2 * pw - s) // sw + 1
    fh, fw = ceil(r / sh), ceil(s / sw)
    gh, gw = ceil((h + 2 * ph) / sh), ceil((w + 2 * pw) / sw)
    padh, padw = gh - fh + 1, gw - fw + 1
    assert padh >= dh and padw >= dw

    def random_values(count):
        nonlocal seed
        values = []
        for _ in range(count):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            values.append(((seed >> 8) % 2001 - 1000) / 1000.0)
        return values

    filt = random_values(k * c * r * s)
    diff = random_values(n * k * dh * dw)
    direct = [0.0] * (n * c * h * w)
    folded_filter = [0.0] * (k * c * sh * sw * fh * fw)
    folded_grad = [0.0] * (n * c * sh * sw * gh * gw)
    folded = [0.0] * len(direct)

    for bn in range(n):
        for ch in range(c):
            for ih in range(h):
                for iw in range(w):
                    value = 0.0
                    for out_ch in range(k):
                        for rh in range(r):
                            oh_num = ih + ph - rh
                            if oh_num < 0 or oh_num % sh:
                                continue
                            oh = oh_num // sh
                            if oh >= dh:
                                continue
                            for rw in range(s):
                                ow_num = iw + pw - rw
                                if ow_num < 0 or ow_num % sw:
                                    continue
                                ow = ow_num // sw
                                if ow < dw:
                                    value += filt[off4(out_ch, ch, rh, rw, c, r, s)] * diff[
                                        off4(bn, out_ch, oh, ow, k, dh, dw)
                                    ]
                    direct[off4(bn, ch, ih, iw, c, h, w)] = value

    for out_ch in range(k):
        for ch in range(c):
            for rh in range(r):
                for rw in range(s):
                    phase_h, phase_w = rh % sh, rw % sw
                    local_h, local_w = rh // sh, rw // sw
                    fold_ch = ch * sh * sw + phase_h * sw + phase_w
                    folded_filter[
                        off4(out_ch, fold_ch, local_h, local_w, c * sh * sw, fh, fw)
                    ] = filt[off4(out_ch, ch, rh, rw, c, r, s)]

    for bn in range(n):
        for ch in range(c):
            for phase_h in range(sh):
                for phase_w in range(sw):
                    fold_ch = ch * sh * sw + phase_h * sw + phase_w
                    for ih in range(gh):
                        for iw in range(gw):
                            value = 0.0
                            for out_ch in range(k):
                                for tap_h in range(fh):
                                    oh = ih - tap_h
                                    if oh < 0 or oh >= dh:
                                        continue
                                    for tap_w in range(fw):
                                        ow = iw - tap_w
                                        if 0 <= ow < dw:
                                            value += folded_filter[
                                                off4(out_ch, fold_ch, tap_h, tap_w,
                                                     c * sh * sw, fh, fw)
                                            ] * diff[off4(bn, out_ch, oh, ow, k, dh, dw)]
                            folded_grad[
                                off4(bn, fold_ch, ih, iw, c * sh * sw, gh, gw)
                            ] = value

    for bn in range(n):
        for ch in range(c):
            for ih in range(h):
                for iw in range(w):
                    extended_h, extended_w = ih + ph, iw + pw
                    phase_h, phase_w = extended_h % sh, extended_w % sw
                    fold_ch = ch * sh * sw + phase_h * sw + phase_w
                    folded[off4(bn, ch, ih, iw, c, h, w)] = folded_grad[
                        off4(bn, fold_ch, extended_h // sh, extended_w // sw,
                             c * sh * sw, gh, gw)
                    ]

    mismatches = sum(
        abs(a - b) > 2e-6 * max(1.0, abs(a)) for a, b in zip(direct, folded)
    )
    max_error = max((abs(a - b) for a, b in zip(direct, folded)), default=0.0)
    print(
        f"N={n} C={c} K={k} HxW={h}x{w} RxS={r}x{s} "
        f"stride={sh}x{sw} pad={ph}x{pw} diff={dh}x{dw} "
        f"paddedDiff={padh}x{padw} foldedGrad={gh}x{gw} "
        f"maxAbs={max_error:.8g} mismatches={mismatches}/{len(direct)}"
    )
    return mismatches == 0


CASES = (
    (1, 2, 3, 9, 11, 3, 3, 2, 3, 1, 1),
    (2, 3, 2, 10, 14, 4, 5, 2, 3, 0, 0),
    (1, 1, 4, 7, 8, 4, 2, 3, 2, 1, 2),
    (1, 2, 2, 8, 9, 1, 1, 3, 2, 0, 0),
)

passed = sum(run_case(*case, 0x51F15E5D + index) for index, case in enumerate(CASES))
print(f"{'PASS' if passed == len(CASES) else 'FAIL'}: {passed}/{len(CASES)} cases")
raise SystemExit(0 if passed == len(CASES) else 1)
