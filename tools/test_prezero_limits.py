import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
source = (root / "kexts/NVRMFB/fb/nvrm-fb.cpp").read_text(encoding="utf-8")

begin = source.index("    enum {\n        kPrezeroMaxBuckets =")
fields = source[begin:source.index("    bool prezeroDrain(", begin)]
begin = source.index("bool NVRMNVDAFramebuffer::prezeroIsHotSizeLocked(")
methods = source[begin:source.index("bool NVRMNVDAFramebuffer::prezeroDrain(", begin)]

fixture = r"""
#include <cassert>
#include <cstdint>
using NvU64 = unsigned long long;
using SInt32 = int;
using SInt64 = long long;
using IOLock = void;
using IORecursiveLock = void;
using thread_call_t = void *;
using thread_call_param_t = void *;
static int gVramPrezero = 1;
static SInt64 gCntPrezeroBlocked, gLastPrezeroBlockedColdSlots, gLastPrezeroBlockedColdBytes;
static SInt64 gCntPrezeroBlockedZeroCold, gPrezeroPoolSlots, gPrezeroPoolBytes;
static int OSAddAtomic(int n, volatile SInt32 *p) { return __atomic_fetch_add(p, n, __ATOMIC_RELAXED); }
static void OSAddAtomic64(SInt64 n, SInt64 *p) { *p += n; }
struct NVRMNVDAFramebuffer {
    SInt32 fStopping = 0;
@@FIELDS@@
};
@@METHODS@@
using Fb = NVRMNVDAFramebuffer;
constexpr NvU64 MiB = 1ull << 20;
static_assert(Fb::kPrezeroMinBar1 == 512 * MiB);
static_assert(Fb::kPrezeroMaxBlock == 8 * MiB && Fb::kPrezeroMaxBytes == 64 * MiB);
static_assert(Fb::kPrezeroMaxBuckets == 8 && Fb::kPrezeroPerBucket == 4 && Fb::kPrezeroMaxSlots == 32);
static void fill(Fb &fb, unsigned count, NvU64 size) {
    while (count--) {
        fb.fPrezeroSlots[fb.fPrezeroCount++].size = size;
        fb.fPrezeroBytes += size;
        ++gPrezeroPoolSlots;
        gPrezeroPoolBytes += size;
    }
}
int main() {
    bool evict = false;
    Fb fb;
    fb.fPrezeroBuckets[7] = {8 * MiB, 1};
    fb.fPrezeroBuckets[0] = {8 * MiB + 1, 2};
    fb.fPrezeroBuckets[1] = {36 * MiB, 3};
    assert(fb.prezeroPickNextLocked(&evict, true) == 8 * MiB && !evict);
    fb.fPrezeroSuspended = true;
    assert(fb.prezeroPickNextLocked(&evict, true) == 0);
    fb.fPrezeroSuspended = false;
    gVramPrezero = 0;
    assert(fb.prezeroPickNextLocked(&evict, true) == 0);
    gVramPrezero = 1;
    fill(fb, 4, 8 * MiB);
    assert(fb.prezeroPickNextLocked(&evict, true) == 0 && !evict);
    Fb bytes;
    bytes.fPrezeroBuckets[0] = {8 * MiB, 1};
    fill(bytes, 8, 7 * MiB);
    assert(bytes.prezeroPickNextLocked(&evict, true) == 8 * MiB && !evict);
    fill(bytes, 1, 8 * MiB);
    assert(bytes.prezeroPickNextLocked(&evict, true) == 0 && evict);
    Fb::NVPrezeroSlot victim{};
    assert(bytes.prezeroEvictOneLocked(&victim) && victim.size == 7 * MiB);
    assert(bytes.fPrezeroBytes == 57 * MiB);
    Fb slots;
    slots.fPrezeroBuckets[0] = {2 * MiB, 1};
    fill(slots, 32, MiB);
    assert(slots.prezeroPickNextLocked(&evict, true) == 0 && evict);
    assert(slots.prezeroEvictOneLocked(&victim) && slots.fPrezeroCount == 31);
    assert(slots.prezeroPickNextLocked(&evict, true) == 2 * MiB && !evict);
}
"""

with tempfile.TemporaryDirectory(prefix="prezero-limits-") as tmp:
    cpp = Path(tmp) / "limits.cpp"
    binary = Path(tmp) / "limits"
    cpp.write_text(fixture.replace("@@FIELDS@@", fields).replace("@@METHODS@@", methods))
    subprocess.run(["xcrun", "clang++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(binary)],
                   check=True)
    subprocess.run([str(binary)], check=True)

assert "static int gVramPrezero = 1;" in source
assert "fBarLen >= kPrezeroMinBar1 && want <= kPrezeroMaxBlock" in source
assert "NVPrezeroSlot fPrezeroSlots[kPrezeroMaxSlots]" in source
assert "NVPrezeroBucket fPrezeroBuckets[kPrezeroMaxBuckets]" in source
assert "NVPrezeroSlot gone[kPrezeroMaxSlots];" in source
assert "kPrezeroLargeBar1" not in source
print("PASS: fixed r4 prezero limits, bucket selection, suspension, byte and slot eviction")
