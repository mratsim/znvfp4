// Constantine
// Copyright (c) 2018-2019    Status Research & Development GmbH
// Copyright (c) 2020-Present Mamy André-Ratsimbazafy
// Licensed and distributed under either of
//   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
//   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
// at your option. This file may not be copied, modified, or distributed except according to those terms.

const builtin = @import("builtin");

// CPU Query
// ----------------------------------------------------------------------

const CpuIdRegs = packed struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

fn cpuid(eax: u32) CpuIdRegs {
    // Query the CPU
    //
    // CPUID is a very slow operation, 27-70 cycles, ~120 latency
    //   - https://uops.info/table.html
    //   - https://www.agner.org/optimize/instruction_tables.pdf
    //
    // and need to be cached if CPU capabilities are needed in a hot path

    const ecx: u32 = 0; // For SIMD detection ecx is never used
    var eax_out: u32 = undefined;
    var ebx_out: u32 = undefined;
    var ecx_out: u32 = undefined;
    var edx_out: u32 = undefined;

    // Note: https://bugs.llvm.org/show_bug.cgi?id=17907
    // AddressSanitizer + -mstackrealign might not respect RBX clobbers.
    asm volatile ("cpuid"
        : [_] "={eax}" (eax_out),
          [_] "={ebx}" (ebx_out),
          [_] "={ecx}" (ecx_out),
          [_] "={edx}" (edx_out),
        : [_] "{eax}" (eax),
          [_] "{ecx}" (ecx),
    );

    return .{ .eax = eax_out, .ebx = ebx_out, .ecx = ecx_out, .edx = edx_out };
}

// CPU Name
// ----------------------------------------------------------------------

pub fn cpuName_x86() [48]u8 {
    const leaves = [3]CpuIdRegs{
        cpuid(0x80000002),
        cpuid(0x80000003),
        cpuid(0x80000004),
    };

    return @bitCast(leaves);
}

// CPU Features
// ----------------------------------------------------------------------
//
// Design considerations
// - An enum might feel natural to organize all x86 features,
//   however new features regularly come
//   and this means all switches over the enum need to be updated
//   and code recompiled if the enum is part of the public API.
//   see also the "expression problem".
// - Caching CPUID calls
// - Dead-code elimination via LTO
//   with individual bools, if none are used except at initialization,
//   LTO can eliminate the bools (unlike with an object)
// - If heterogenous systems have ISA differences between cores
//   like PPU/SPU on IBM Cell/Playstation 3
//   or Alder Lake temporary AVX512 on Performance cores but not on Efficiency cores
//   we can more easily extend procedures with a core ID (+ getCurrentCoreID())
//   and a sensible default parameter to avoid refactoring all call sites.
// - Documentation. The docgen is focused on documenting functions.
// - We keep only useful functions rather than aim for exhaustiveness
//   - for example "prefetch" is covered by compiler `builtin_prefetch()`.
//   - Deprecated sets like 3DNow, SSE4a, ABM, FMA4, XOP, TSX, MPX, ... aren't listed.
//   - Trusted enclave features like SGX, TDX or TEE should be managed at a higher level.
//   - Xeon Phi instructions are not listed.

// 1999 - Pentium 3, 2001 - Athlon XP
var has_sse_impl = false;
// 2000 - Pentium 4 Willamette
var has_sse2_impl = false;
// 2004 - Pentium 4 Prescott
var has_sse3_impl = false;
var has_cas16b_impl = false;
// 2006 - Core 2 Merom
var has_ssse3_impl = false;
// 2007 - Core 2 Penryn
var has_sse41_impl = false;
// 2007 - Core iX-XXX Nehalem
var has_sse42_impl = false;
var has_popcnt_impl = false;
// 2010 - Core iX-XXX Westmere
var has_aes_impl = false;
var has_clmul_impl = false;           // Carry-less multiplication
// 2011 - Core iX-2XXX Sandy Bridge
var has_avx_impl = false;
// 2012 - Core iX-3XXX Ivy Bridge
var has_rdrand_impl = false;
// 2013 - Core iX-4XXX Haswell
var has_avx2_impl = false;
var has_fma3_impl = false;
var has_bmi1_impl = false;            // LZCNT, TZCNT
var has_bmi2_impl = false;            // MULX, RORX, SARX, SHRX, SHLX
// 2014 - Core iX-5XXX Broadwell
var has_adx_impl = false;             // ADCX, ADOX                AMD: Zen 1st gen - 2017
var has_rdseed_impl = false;
// 2017 - Core iX-7XXXX Skylake-X
var has_avx512f_impl = false;         // AVX512 Foundation
var has_avx512bw_impl = false;        // AVX512 Byte and Word
var has_avx512dq_impl = false;        // AVX512 DoubleWord and QuadWord
var has_avx512vl_impl = false;        // AVX512 Vector Length Extension (AVX512 instructions ported to SSE and AVX)
var has_avx512cd_impl = false;        // AVX512 Conflict Detection
// 2019 - Ice-Lake & Core iX-10XXX Comet Lake
var has_sha_impl = false;             //                           AMD: Zen 1st gen - 2017
var has_gfni_impl = false;            // Galois Field New Instruction (SSE, AVX, AVX512)
var has_vector_aes_impl = false;      // Vector AES
var has_vector_clmul_impl = false;    // Vector Carry-Less Multiplication
var has_avx512_ifma_impl = false;     // AVX512 Integer Fused-Multiply-Add
var has_avx512_popcount_impl = false; // AVX512 Vector Popcount double and quadword
var has_avx512_vnni_impl = false;     // AVX512 Vector Neural Network Instruction (Note: They multiply-accumulate bytes or integers, https://en.wikichip.org/wiki/x86/avx512_vnni)
var has_avx512_vbmi_impl = false;     // AVX512 Bit Manipulation 1
var has_avx512_vbmi2_impl = false;    // AVX512 Bit Manipulation 2
var has_avx512_bitalg_impl = false;   // AVX512 Bit ALgorithm

inline fn testBit(input: u32, bit: u5) bool {
    return (@as(u32, 1) << bit) & input != 0;
}

fn detectCpuFeaturesX86() callconv(.c) void {
    const leaf1 = cpuid(1);
    const leaf7 = cpuid(7);

    // leaf 1, ecx
    has_sse3_impl = testBit(leaf1.ecx, 0);
    has_clmul_impl = testBit(leaf1.ecx, 1);
    has_ssse3_impl = testBit(leaf1.ecx, 9);
    has_fma3_impl = testBit(leaf1.ecx, 12);
    has_cas16b_impl = testBit(leaf1.ecx, 13);
    has_sse41_impl = testBit(leaf1.ecx, 19);
    has_sse42_impl = testBit(leaf1.ecx, 20);
    has_popcnt_impl = testBit(leaf1.ecx, 23);
    has_aes_impl = testBit(leaf1.ecx, 25);
    has_avx_impl = testBit(leaf1.ecx, 28);
    has_rdrand_impl = testBit(leaf1.ecx, 30);

    // leaf 1, edx
    has_sse_impl = testBit(leaf1.edx, 25);
    has_sse2_impl = testBit(leaf1.edx, 26);

    // leaf 7, ebx
    has_bmi1_impl = testBit(leaf7.ebx, 3);
    has_avx2_impl = testBit(leaf7.ebx, 5);
    has_bmi2_impl = testBit(leaf7.ebx, 8);
    has_avx512f_impl = testBit(leaf7.ebx, 16);
    has_avx512dq_impl = testBit(leaf7.ebx, 17);
    has_rdseed_impl = testBit(leaf7.ebx, 18);
    has_adx_impl = testBit(leaf7.ebx, 19);
    has_avx512_ifma_impl = testBit(leaf7.ebx, 21);
    has_avx512cd_impl = testBit(leaf7.ebx, 28);
    has_sha_impl = testBit(leaf7.ebx, 29);
    has_avx512bw_impl = testBit(leaf7.ebx, 30);
    has_avx512vl_impl = testBit(leaf7.ebx, 31);

    // leaf 7, ecx
    has_avx512_vbmi_impl = testBit(leaf7.ecx, 1);
    has_avx512_vbmi2_impl = testBit(leaf7.ecx, 6);
    has_gfni_impl = testBit(leaf7.ecx, 8);
    has_vector_aes_impl = testBit(leaf7.ecx, 9);
    has_vector_clmul_impl = testBit(leaf7.ecx, 10);
    has_avx512_vnni_impl = testBit(leaf7.ecx, 11);
    has_avx512_bitalg_impl = testBit(leaf7.ecx, 12);
    has_avx512_popcount_impl = testBit(leaf7.ecx, 14);
}

// Run detection at program/library load time.
// ----------------------------------------------------------------------
const init_section =
    if (builtin.os.tag.isDarwin()) "__DATA,__mod_init_func"
    else if (builtin.os.tag == .windows) ".CRT$XCU"
    else ".init_array"; // Linux, BSD, ...

export var detect_cpu_features_x86_init_entry: *const fn () callconv(.c) void linksection(init_section) = &detectCpuFeaturesX86;

// Public CPU feature detection
// ----------------------------------------------------------------------

// 1999 - Pentium 3, 2001 - Athlon XP
pub inline fn hasSse() bool {
    return has_sse_impl;
}

// 2000 - Pentium 4 Willamette
pub inline fn hasSse2() bool {
    return has_sse2_impl;
}

// 2004 - Pentium 4 Prescott
pub inline fn hasSse3() bool {
    return has_sse3_impl;
}

pub inline fn hasCas16B() bool {
    // Compare-and-swap 128-bit (16 bytes) support
    return has_cas16b_impl;
}

// 2006 - Core 2 Merom
pub inline fn hasSsse3() bool {
    return has_ssse3_impl;
}

// 2007 - Core 2 Penryn
pub inline fn hasSse41() bool {
    return has_sse41_impl;
}

// 2007 - Core iX-XXX Nehalem
pub inline fn hasSse42() bool {
    return has_sse42_impl;
}

pub inline fn hasPopcnt() bool {
    return has_popcnt_impl;
}

// 2010 - Core iX-XXX Westmere
pub inline fn hasAes() bool {
    return has_aes_impl;
}

pub inline fn hasCLMUL() bool {
    // Carry-less multiplication support
    return has_clmul_impl;
}

// 2011 - Core iX-2XXX Sandy Bridge
pub inline fn hasAvx() bool {
    return has_avx_impl;
}

// 2012 - Core iX-3XXX Ivy Bridge
pub inline fn hasRdrand() bool {
    return has_rdrand_impl;
}

// 2013 - Core iX-4XXX Haswell
pub inline fn hasAvx2() bool {
    return has_avx2_impl;
}

pub inline fn hasFma3() bool {
    return has_fma3_impl;
}

pub inline fn hasBmi1() bool {
    // LZCNT, TZCNT support
    return has_bmi1_impl;
}

pub inline fn hasBmi2() bool {
    // MULX, RORX, SARX, SHRX, SHLX
    return has_bmi2_impl;
}

// 2014 - Core iX-5XXX Broadwell
pub inline fn hasAdx() bool {
    // ADCX, ADOX support; AMD Zen 1st gen - 2017
    return has_adx_impl;
}

pub inline fn hasRdseed() bool {
    return has_rdseed_impl;
}

// 2017 - Core iX-7XXXX Skylake-X
pub inline fn hasAvx512f() bool {
    // AVX512 Foundation support
    return has_avx512f_impl;
}

pub inline fn hasAvx512bw() bool {
    // AVX512 Byte-and-Word support
    return has_avx512bw_impl;
}

pub inline fn hasAvx512dq() bool {
    // AVX512 DoubleWord and QuadWord support
    return has_avx512dq_impl;
}

pub inline fn hasAvx512vl() bool {
    // AVX512 Vector Length Extension
    return has_avx512vl_impl;
}

pub inline fn hasAvx512cd() bool {
    // AVX512 Conflict Detection
    return has_avx512cd_impl;
}

// 2019 - Ice-Lake & Core iX-10XXX Comet Lake
pub inline fn hasSha() bool {
    // SHA hash function primitive; AMD Zen 1st gen - 2017
    return has_sha_impl;
}

pub inline fn hasGfni() bool {
    // Galois Field New Instruction support
    return has_gfni_impl;
}

pub inline fn hasVectorAes() bool {
    return has_vector_aes_impl;
}

pub inline fn hasVectorClMul() bool {
    // Vector Carry-Less Multiplication support
    return has_vector_clmul_impl;
}

pub inline fn hasAvx512Ifma() bool {
    // AVX512 Integer Fused-Multiply-Add support
    return has_avx512_ifma_impl;
}

pub inline fn hasAvx512Popcount() bool {
    return has_avx512_popcount_impl;
}

pub inline fn hasAvx512vnni() bool {
    // AVX512 Vector Neural Network Instruction
    return has_avx512_vnni_impl;
}

pub inline fn hasAvx512vbmi() bool {
    return has_avx512_vbmi_impl;
}

pub inline fn hasAvx512vbmi2() bool {
    return has_avx512_vbmi2_impl;
}

pub inline fn hasAvx512bitalg() bool {
    // AVX512 Bit ALgorithm
    return has_avx512_bitalg_impl;
}

// Unit tests
// ----------------------------------------------------------------------
test "CPU Name (x86)" {
    const std = @import("std");
    const raw = cpuName_x86();

    // Note: this can fail in VMs with a generic CPU
    // or if you are a madlad running Via or Cyrix ...
    const is_intel = std.mem.indexOf(u8, &raw, "Intel") != null;
    const is_amd = std.mem.indexOf(u8, &raw, "AMD") != null;

    std.debug.print("CPU: '{s}'\n", .{raw});
    try std.testing.expect(is_intel or is_amd);
}
