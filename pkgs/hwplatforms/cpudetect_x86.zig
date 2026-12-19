// Constantine
// Copyright (c) 2018-2019    Status Research & Development GmbH
// Copyright (c) 2020-Present Mamy André-Ratsimbazafy
// Licensed and distributed under either of
//   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
//   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
// at your option. This file may not be copied, modified, or distributed except according to those terms.

const std = @import("std");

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
  asm volatile (
    "cpuid"
      : [_] "={eax}"(eax_out), [_] "={ebx}"(ebx_out), [_] "={ecx}"(ecx_out), [_] "={edx}"(edx_out)
      : [_] "{eax}"(eax), [_] "{ecx}"(ecx)
  );

  return .{ .eax = eax_out, .ebx = ebx_out, .ecx = ecx_out, .edx = edx_out};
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

// Unit tests
// ----------------------------------------------------------------------
test "CPU Name (x86)" {
    const raw = cpuName_x86();

    // Note: this can fail in VMs with a generic CPU
    // or if you are a madlad running Via or Cyrix ...
    const is_intel = std.mem.indexOf(u8, &raw, "Intel") != null;
    const is_amd = std.mem.indexOf(u8, &raw, "AMD") != null;

    std.debug.print("CPU: '{s}'\n", .{raw});
    try std.testing.expect(is_intel or is_amd);
}