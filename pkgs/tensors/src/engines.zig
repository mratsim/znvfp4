// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Abstraction over devices
// -----------------------------------------------------------------------
//
//  DeviceMem is memory + backend "concept". Holds pointer and/or memory handle + allocator.
//  Engines own runtime memory and execution resources, copies host<->device if any

const std = @import("std");
const MemAlign = 64;

// DeviceMem duck-typed protocol:
//   - ElemType: comptime element type T
//   - deinit(self: *@This()) void
// Concrete backends provide their own storage/handle fields.
//
// As tensors can be views over the same memory (due to slicing)
// DeviceMem must be a shared_pointer / have reference semantics
// Furthermore, terabytes could be allocated so we need to make sure
// garbage collection is done deterministically as soon as a tensor is unused.

pub fn CpuMem(comptime T: type) type {
    return struct {
        pub const ElemType = T;

        data: []align(MemAlign) T,
        data_allocator: std.mem.Allocator,

        pub fn alloc(allocator: std.mem.Allocator, len: usize) !@This() {
            return .{
                .data = try allocator.alignedAlloc(T, std.mem.Alignment.fromByteUnits(MemAlign), len),
                .data_allocator = allocator,
            };
        }

        pub fn deinit(self: *@This()) void {
            self.data_allocator.free(self.data);
        }
    };
}

pub const CpuEngine = struct {
    allocator: std.mem.Allocator,

    pub fn alloc(self: CpuEngine, comptime T: type, len: usize) !CpuMem(T) {
        return CpuMem(T).alloc(self.allocator, len);
    }
};

// GPU extension:
//   pub fn CudaMem(comptime T: type) type { ... }
