from pathlib import Path
import os
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
text = (root / 'kexts/NVRMFB/fb/nvrm-fb.cpp').read_text()

def block(start, end, source=text):
    i = source.index(start)
    return source[i:source.index(end, i)]

pool = block('    enum {\n        kPrezeroMaxBucketsCap', '    IOLock *fPrezeroLock')
pool += block('    NVPrezeroSlot fPrezeroSlots[', '    static void prezeroFire(')
pool += block('    bool prezeroIsHotSizeLocked(', '    unsigned fVblReg')
body = block('bool NVRMNVDAFramebuffer::prezeroIsHotSizeLocked(', 'bool NVRMNVDAFramebuffer::prezeroDrain(')
body += block('bool NVRMNVDAFramebuffer::prezeroDrainUnderGate(', 'void NVRMNVDAFramebuffer::prezeroFire(')
grant = block('bool NVRMNVDAFramebuffer::vramGrant(', '        if (needRefill && fPrezeroCall')
assert grant.index('NVRMDisplayGate gate;') < grant.index('IOLockLock(fPrezeroLock)') < grant.index('prezeroNoteDisplayLocked();') < grant.index('IOLockUnlock(fPrezeroLock)')
assert 'prezeroReplaceableLocked' not in body[body.index('bool NVRMNVDAFramebuffer::prezeroDrainUnderGate('):]
take = grant[grant.index('        const unsigned maxBuckets = prezeroMaxBuckets();'):]
eligibility = block('    } else if (fBarLen >= kPrezeroMinBar1', ') {', grant).split('else if (', 1)[1]
fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
using NvU64 = unsigned long long;
using NvU32 = unsigned;
using SInt64 = long long;
using SInt32 = int;
static int gVramPrezero = 1;
static SInt64 gPrezeroPoolSlots, gPrezeroPoolBytes, gLastPrezeroBlockedColdSlots, gLastPrezeroBlockedColdBytes;
static SInt64 gCntPrezeroBlocked, gCntPrezeroBlockedZeroCold, gVramMappedBytes, gCntPrezeroDrained;
static void OSAddAtomic64(SInt64 delta, SInt64 *n) { *n += delta; }
static int OSAddAtomic(int n, volatile SInt32 *p) { assert(!n); return *p; }
static void IOLockLock(bool *held) { assert(!*held); *held = true; }
static void IOLockUnlock(bool *held) { assert(*held); *held = false; }
static constexpr int NVKMS_KAPI_MAPPING_TYPE_KERNEL = 2;
struct NvKmsKapiDevice {};
struct NvKmsKapiMemory {};
struct NvKmsKapiFunctionsTable {
    void unmapMemory(NvKmsKapiDevice *, NvKmsKapiMemory *, int, void *) { assert(false); }
    void freeMemory(NvKmsKapiDevice *, NvKmsKapiMemory *) { ++freed; }
    unsigned freed = 0;
};
static constexpr NvU64 MiB = 1ull << 20, unit = 65536, frame = 507 * unit;
struct NVRMNVDAFramebuffer {
    NvU64 fBarLen = 8192 * MiB;
    NvU32 fPitch = 3840 * 4, fH = 2160;
    SInt32 fStopping = 0;
    bool held = false;
    bool *fPrezeroLock = &held;
    NvKmsKapiFunctionsTable kms;
    unsigned displayRefills = 0, backgroundPrimes = 0, usedPrimes = 0;
@@POOL@@
    unsigned count(NvU64 size) const {
        unsigned n = 0;
        for (unsigned i = 0; i < fPrezeroCount; ++i) n += fPrezeroSlots[i].size == size;
        return n;
    }
    void check() const {
        NvU64 sum = 0;
        for (unsigned i = 0; i < fPrezeroCount; ++i) sum += fPrezeroSlots[i].size;
        assert(!held && sum == fPrezeroBytes && sum <= prezeroMaxBytes() && fPrezeroCount <= prezeroMaxSlots());
        assert(sum == NvU64(gPrezeroPoolBytes) && fPrezeroCount == gPrezeroPoolSlots);
    }
    void add(NvU64 size) {
        assert(size && fPrezeroCount < prezeroMaxSlots());
        fPrezeroSlots[fPrezeroCount++] = {&kms, nullptr, nullptr, nullptr, 0, size};
        fPrezeroBytes += size;
        ++gPrezeroPoolSlots;
        gPrezeroPoolBytes += size;
        check();
    }
    void refill() {
        for (unsigned step = 0; step < 2 * kPrezeroMaxSlotsCap + 1; ++step) {
            bool evict = true;
            bool prime = true;
            NvU64 size = prezeroPickNextLocked(&evict, false, &prime);
            if (prime) {
                assert(!evict && fPrezeroCount && size == fPrezeroDisplayBytes && !count(size));
                assert(!prezeroIsHotSizeLocked(size) && NVRMFB_PREZERO_DISPLAY_RESERVE == 2);
                backgroundPrimes++;
            }
            if (evict) {
                NVPrezeroSlot victim = {};
                assert(!size && prezeroEvictOneLocked(&victim));
                assert(victim.size && !prezeroIsHotSizeLocked(victim.size));
                check();
            } else if (size) {
                displayRefills += size == frame;
                add(size);
#if NVRMFB_PREZERO_DISPLAY_RESERVE == 2
                fPrezeroSlots[fPrezeroCount-1].primed = prime;
#endif
            } else return;
        }
        assert(false);
    }
    bool take(NvU64 want) {
        if (!(@@ELIGIBLE@@)) return false;
@@TAKE@@
        assert(!gotHit || hit.size == want);
#if NVRMFB_PREZERO_DISPLAY_RESERVE == 2
        if (gotHit && hit.primed) usedPrimes++;
#endif
        check();
        if (needRefill) refill();
        return gotHit;
    }
};
@@BODY@@
int main() {
#if defined(NVRMFB_PREZERO_R4_LIMITS) && NVRMFB_PREZERO_R4_LIMITS == 1
    for (unsigned bar : {256u, 511u, 512u, 2047u, 2048u, 4096u, 8192u, 16384u}) {
        NVRMNVDAFramebuffer fb;
        fb.fBarLen = bar * MiB;
        fb.prezeroNoteDisplayLocked();
        assert(!fb.fPrezeroDisplayBytes && !fb.take(frame) && !fb.take(8 * MiB + unit));
        assert(!fb.fPrezeroTick && !fb.fPrezeroCount && !fb.take(8 * MiB));
        if (bar < 512) {
            assert(!fb.fPrezeroTick && !fb.fPrezeroCount);
            continue;
        }
        assert(fb.count(8 * MiB) == 4 && fb.take(8 * MiB));
        fb.take(7 * MiB);
        fb.take(MiB);
        assert(fb.fPrezeroBytes == 64 * MiB);
        assert(fb.prezeroDrainUnderGate(8 * MiB) && fb.fPrezeroBytes <= 56 * MiB);
        assert(fb.prezeroDrainUnderGate());
        for (auto &bucket : fb.fPrezeroBuckets) bucket = {};
        for (unsigned n = 1; n <= 8; ++n) fb.take(n * unit);
        assert(fb.fPrezeroCount == 32);
        for (unsigned n = 1; n <= 8; ++n) assert(fb.count(n * unit) == 4);
        std::mt19937 rng(bar);
        for (unsigned i = 0; i < 6000; ++i) {
            const NvU64 size = (1 + rng() % 144) * unit;
            const auto tick = fb.fPrezeroTick;
            fb.take(size);
            assert(fb.fPrezeroTick == tick + (size <= 8 * MiB));
            assert(!fb.fPrezeroDisplayBytes && !fb.backgroundPrimes && !fb.displayRefills);
            assert(fb.fPrezeroBytes <= 64 * MiB && fb.fPrezeroCount <= 32);
            for (unsigned j = 0; j < fb.fPrezeroCount; ++j) assert(fb.fPrezeroSlots[j].size <= 8 * MiB);
            fb.check();
        }
        fb.fStopping = 1;
        bool evict = true;
        assert(!fb.prezeroPickNextLocked(&evict, true) && !evict);
        assert(fb.prezeroDrainUnderGate() && !fb.fPrezeroCount);
        fb.check();
    }
    std::puts("PASS r4 limits with r13 reserve policy, 36000 mixed grants, pressure and drain");
    return 0;
#endif
    constexpr bool enabled = NVRMFB_PREZERO_DISPLAY_RESERVE != 0;
    constexpr bool primeMode = NVRMFB_PREZERO_DISPLAY_RESERVE == 2;
    if (primeMode) {
        for (unsigned left = 0; left <= 3; ++left) {
            NVRMNVDAFramebuffer probe;
            probe.prezeroNoteDisplayLocked();
            probe.fPrezeroDisplayBurst = false;
            for (unsigned i = 0; i < probe.prezeroMaxSlots() - left; ++i) {
                const NvU64 size = (i % 11 + 1) * unit;
                probe.fPrezeroBuckets[i % 11] = {size, ++probe.fPrezeroTick};
                probe.add(size);
            }
            probe.fPrezeroBuckets[11] = {frame, ++probe.fPrezeroTick};
            const unsigned initial = probe.fPrezeroCount;
            assert(!probe.prezeroLastDisplayFitsLocked(unit, 0));
            assert(!probe.prezeroLastDisplayFitsLocked(frame, 1));
            bool evict = true, speculative = true;
            const auto want = probe.prezeroPickNextLocked(&evict, true, &speculative);
            assert(want == (left ? frame : 0) && !evict && !speculative);
            probe.refill();
            assert(probe.count(frame) == unsigned(left != 0));
            assert(probe.fPrezeroCount == initial + unsigned(left != 0));
            assert(!probe.kms.freed && probe.prezeroDrainUnderGate());
        }
        {
            NVRMNVDAFramebuffer probe;
            probe.prezeroNoteDisplayLocked();
            probe.fPrezeroDisplayBurst = false;
            probe.fPrezeroBuckets[0] = {34 * MiB, ++probe.fPrezeroTick};
            probe.fPrezeroBuckets[1] = {32 * MiB, ++probe.fPrezeroTick};
            probe.fPrezeroBuckets[2] = {frame, ++probe.fPrezeroTick};
            for (unsigned i = 0; i < 6; ++i) probe.add(34 * MiB);
            probe.add(32 * MiB);
            assert(!probe.prezeroLastDisplayFitsLocked(frame, 0));
            probe.refill();
            assert(!probe.count(frame) && !probe.kms.freed && probe.prezeroDrainUnderGate());
        }
        unsigned hits = 0;
        for (unsigned seed = 0; seed < 28; ++seed) {
            NVRMNVDAFramebuffer probe;
            std::mt19937 rng(seed);
            for (unsigned j = 0; j < 55; ++j) probe.take((1 + rng() % 52) * unit);
            probe.take(frame);
            for (unsigned i = 0; i < 60; ++i) {
                if (i % 3 == 1)
                    for (unsigned n = 2; n <= 17; ++n) probe.take((n == 16 ? 15 : n) * unit);
                hits += probe.take(frame);
                probe.check();
            }
            assert(probe.prezeroDrainUnderGate());
        }
        assert(hits == 28 * 60);
        std::printf("replenished mixed display grants=%u/1680\n", hits);
    }
    unsigned primed = 0;
    for (unsigned pass = 0; pass < 32; ++pass) {
        NVRMNVDAFramebuffer probe;
        probe.prezeroNoteDisplayLocked();
        bool evict = true, warm = true;
        assert(!probe.prezeroPickNextLocked(&evict, false, &warm) && !evict && !warm);
        assert(!probe.take(unit));
        assert(probe.fPrezeroSlots[0].size == unit);
        assert(probe.count(frame) == unsigned(primeMode));
        for (unsigned i = 2; i <= 28; ++i) probe.take((2 + (pass + i * 7) % 33) * unit);
        assert(!probe.prezeroIsHotSizeLocked(frame));
        assert(probe.count(frame) == unsigned(primeMode));
        assert(probe.backgroundPrimes == unsigned(primeMode));
        primed += probe.take(frame);
        assert(probe.usedPrimes == unsigned(primeMode));
        assert(probe.prezeroDrainUnderGate());
        probe.check();
    }
    assert(primed == (primeMode ? 32u : 0u));
    std::printf("reserve=%u cold-first=%u/32\n",unsigned(NVRMFB_PREZERO_DISPLAY_RESERVE),primed);
    {
        NVRMNVDAFramebuffer probe;
        probe.fH = 1080;
        probe.take(unit);
        assert(!probe.backgroundPrimes && !probe.count(frame));
        assert(probe.prezeroDrainUnderGate());
        probe.fBarLen = 2048 * MiB;
        probe.fH = 2160;
        probe.take(2*unit);
        assert(!probe.backgroundPrimes && !probe.count(frame));
        assert(probe.prezeroDrainUnderGate());
        probe.fBarLen = 8192*MiB;
        probe.prezeroNoteDisplayLocked();
        for (auto &b : probe.fPrezeroBuckets) b = {};
        bool evict=true, warm=true;
        for (unsigned i=0;i<probe.prezeroMaxSlots();i++) probe.add(unit);
        assert(!probe.prezeroPickNextLocked(&evict,false,&warm) && !evict && !warm);
        assert(probe.prezeroDrainUnderGate());
        for (int i=0;i<7;i++) probe.add(34*MiB);
        assert(!probe.prezeroPickNextLocked(&evict,false,&warm) && !evict && !warm);
        assert(probe.prezeroDrainUnderGate());
        probe.add(unit);
        for (int i=0;i<3;i++) {
            probe.fStopping=i==0;probe.fPrezeroSuspended=i==1;gVramPrezero=i!=2;
            assert(!probe.prezeroPickNextLocked(&evict,false,&warm) && !evict && !warm);
        }
        gVramPrezero=1;
        probe.fStopping=probe.fPrezeroSuspended=false;
        probe.fPrezeroBuckets[0]={2*unit,++probe.fPrezeroTick};
        assert(probe.prezeroPickNextLocked(&evict,false,&warm)==2*unit && !evict && !warm);
        probe.add(2*unit);
        assert(probe.prezeroPickNextLocked(&evict,false,&warm)==(primeMode?frame:2*unit) && !evict && warm==primeMode);
        assert(probe.prezeroDrainUnderGate());
        probe.check();
    }
    NVRMNVDAFramebuffer fb;
    fb.prezeroNoteDisplayLocked();
    assert(fb.fPrezeroDisplayBytes == (enabled ? frame : 0));
    fb.fBarLen = 2048 * MiB;
    fb.prezeroNoteDisplayLocked();
    assert(!fb.fPrezeroDisplayBytes);
    fb.fBarLen = 8192 * MiB;
    fb.fH = 1080;
    fb.prezeroNoteDisplayLocked();
    assert(!fb.fPrezeroDisplayBytes);
    fb.fPitch = fb.fH = 0xffffffffu;
    fb.prezeroNoteDisplayLocked();
    assert(!fb.fPrezeroDisplayBytes);
    fb.fH = 2160;
    fb.fPitch = 3840 * 4;
    fb.prezeroNoteDisplayLocked();
    assert(!fb.prezeroPickNextLocked(nullptr, true));
    for (int i = 0; i < 6; ++i) fb.add(frame);
    fb.add(frame - unit);
    unsigned cold = 0;
    NvU64 bytes = 0;
    fb.prezeroCountColdLocked(&cold, &bytes);
    assert(cold == 7 - unsigned(enabled) && bytes == cold * frame - unit);
    assert(fb.prezeroDrainUnderGate(6 * frame));
    fb.check();
    assert(fb.kms.freed >= 6 && !fb.count(frame));
    assert(fb.prezeroDrainUnderGate());
    fb.check();
    assert(!fb.take(frame));
    assert(fb.count(frame) == fb.prezeroPerBucket());
    unsigned hits = 0;
    for (int n = 0; n < 10; ++n) {
        for (unsigned i = 2; i <= 17; ++i) fb.take((i == 16 ? 15 : i) * unit);
        assert(fb.count(frame) == unsigned(enabled));
        hits += fb.take(frame);
        assert(fb.take(frame) && fb.take(frame));
    }
    assert(hits == (enabled ? 10u : 0u));
    std::printf("reserve=%d hits=%u/10 display-refills=%u\n", int(NVRMFB_PREZERO_DISPLAY_RESERVE), hits, fb.displayRefills);
    assert(fb.displayRefills == (enabled ? 56 : 86));
    assert(fb.count(frame) == (enabled ? 3 : 6));
    assert(fb.prezeroTargetLocked(unit) == fb.prezeroPerBucket());
    fb.fPrezeroWorking = true;
    assert(fb.take(frame) && fb.take(frame));
    assert(fb.prezeroTargetLocked(frame) == fb.prezeroPerBucket());
    fb.fPrezeroWorking = false;
    fb.refill();
    assert(fb.count(frame) == 6);
    for (unsigned i = 2; i < 18; ++i) fb.take(i * unit);
    fb.fH = 1080;
    for (unsigned i = 20; i < 38; ++i) fb.take(i * unit);
    assert(fb.count(frame) == 0);
    fb.fH = 2160;
    std::mt19937 rng(812);
    for (int n = 0; n < 6000; ++n) {
        fb.take((rng() % 29 == 0) ? frame : (rng() % 48 + 1) * unit);
        fb.check();
        if (!(n % 193)) {
            const NvU64 prev = fb.fPrezeroBytes;
            assert(!fb.prezeroDrainUnderGate(prev + 1) && fb.fPrezeroBytes == prev);
            assert(fb.prezeroDrainUnderGate(prev / 2));
            fb.check();
        }
    }
    assert(fb.prezeroDrainUnderGate());
    fb.fPrezeroBuckets[0] = {unit, ++fb.fPrezeroTick};
    for (unsigned i = 1; i < fb.prezeroMaxBuckets(); ++i) fb.fPrezeroBuckets[i] = {};
    fb.add(frame);
    for (unsigned i = 1; i < fb.prezeroMaxSlots(); ++i) {
        NvU64 size = (i % 11 + 2) * unit;
        fb.fPrezeroBuckets[i % 11 + 1] = {size, i};
        fb.add(size);
    }
    bool needEvict = false;
    assert(!fb.prezeroPickNextLocked(&needEvict, true) && needEvict == !enabled);
    NVRMNVDAFramebuffer::NVPrezeroSlot victim = {};
    assert(fb.prezeroEvictOneLocked(&victim) == !enabled);
    if (enabled) assert(fb.prezeroDrainUnderGate(frame) && !fb.count(frame));
    for (int i = 0; i < 3; ++i) {
        fb.fStopping = i == 0;
        fb.fPrezeroSuspended = i == 1;
        gVramPrezero = i != 2;
        bool evict = true;
        assert(!fb.prezeroPickNextLocked(&evict, false) && !evict);
        NVRMNVDAFramebuffer::NVPrezeroSlot victim = {};
        assert(!fb.prezeroEvictOneLocked(&victim));
    }
    assert(fb.prezeroDrainUnderGate() && !fb.fPrezeroCount);
    fb.check();
}
'''
for key in ('primed','prime_hits','display_hits','display_misses'):
    name='nvrmfb_vram_prezero_'+key
    assert text.count('SYSCTL_QUAD(_debug, OID_AUTO, '+name+', CTLFLAG_RD | CTLFLAG_LOCKED,')==1
    assert text.count('sysctl_register_oid(&sysctl__debug_'+name+');')==1
worker=block('void NVRMNVDAFramebuffer::prezeroFire(', 'bool NVRMNVDAFramebuffer::vramGrant(')
assert worker.count('prezeroPickNextLocked(')==worker.count(', &prime)')==3
assert worker.index('nvu_zero_wide(') < worker.index('(!prime || me->fPrezeroDisplayBytes == allocSize)') < worker.index('.primed = true;')
assert 'if (hit.primed) OSAddAtomic64(1, &gCntPrezeroPrimeHits);' in text
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / 'reserve.cpp'
    exe = Path(tmp) / 'reserve'
    src.write_text(fixture.replace('@@POOL@@', pool).replace('@@BODY@@', body).replace('@@TAKE@@', take).replace('@@ELIGIBLE@@', eligibility))
    for flag, fixed in ((0, False), (1, False), (2, False), (2, True)):
        options = ['-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror', f'-DNVRMFB_PREZERO_DISPLAY_RESERVE={flag}']
        if fixed:
            options.append('-DNVRMFB_PREZERO_R4_LIMITS=1')
        if os.environ.get('PREZERO_SANITIZE'):
            options += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
        subprocess.run(['xcrun', 'clang++', *options, str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
print('PASS display supply churn, memory caps, pressure, drain and stop')
