// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Core tensor datatypes
// -----------------------------------------------------------------------
//
//       Tensor                         Type-erased type
//         |
//         |                           erasure via VTable
//         |
//     TensorImpl                    Implementation genetic over backend and concrete type
//
//  DeviceMem      +       Layout (LayoutBasic or LayoutCuTe)
//     |                      |
//     |                      -->   LayoutBasic supports Tensors up to rank 5
//     |                      -->   LayoutCuTe is for operations that need CuTe Layout Algebra
//     |
//     -->  Memory + backend "concept". Holds pointer and/or memory handle + allocator

const std = @import("std");
const refs = @import("refs.zig");

// #######################################################################
//
//                         Tensor Metadata
//
// #######################################################################

// Datatypes
// -----------------------------------------------------------------------

pub const Dtype = enum(u8) {
    kFp16,
    kBf16,
    kFp32,
};

pub const BF16 = packed struct {
    bits: u16,
};

fn dtypeFromElementType(comptime T: type) Dtype {
    return switch (T) {
        f16 => .kFp16,
        BF16 => .kBf16,
        f32 => .kFp32,
        else => @compileError("unsupported tensor element type"),
    };
}

// Layouts
// -----------------------------------------------------------------------

const MAX_RANK = 5;

const LayoutBasic = struct {
    shape: [MAX_RANK]usize = .{ 0, 0, 0, 0, 0 },
    strides: [MAX_RANK]usize = .{ 0, 0, 0, 0, 0 },
    rank: usize = 0,

    fn init(shape: []const usize) !LayoutBasic {
        if (shape.len > MAX_RANK) {
            return error.UnsupportedRank;
        }

        var layout: LayoutBasic = .{ .rank = shape.len };
        var acc: usize = 1;
        for (0..shape.len) |j| {
            const i = shape.len - 1 - j;
            layout.shape[i] = shape[i];
            layout.strides[i] = acc;
            acc *= shape[i];
        }
        return layout;
    }

    fn initWithStrides(shape: []const usize, strides: []const usize) !LayoutBasic {
        if (shape.len > MAX_RANK) {
            return error.UnsupportedRank;
        }
        if (shape.len != strides.len) {
            return error.InvalidStrides;
        }

        var layout: LayoutBasic = .{ .rank = shape.len };
        for (0..shape.len) |i| {
            layout.shape[i] = shape[i];
            layout.strides[i] = strides[i];
        }
        return layout;
    }

};

// CuTe Layout Algebra
fn LayoutCuTe(comptime Sh: type, comptime St: type) type {
    return struct {
        shape: Sh,
        stride: St,
    };
}

// Device Memory
// -----------------------------------------------------------------------

// DeviceMem duck-typed protocol:
//   - ElemType: comptime element type T
//   - deinit(self: *@This()) void
// Concrete backends provide their own storage/handle fields.
//
// As tensors can be views over the same memory (due to slicing)
// DeviceMem must be a shared_pointer / have reference semantics
// Furthermore, terabytes could be allocated so we need to make sure
// garbage collection is done deterministically as soon as a tensor is unused.

fn CpuMem(comptime T: type) type {
    return struct {
        const ElemType = T;
        const Align = 64;

        data: []align(Align) T,
        allocator: std.mem.Allocator,

        fn alloc(allocator: std.mem.Allocator, len: usize) !@This() {
            return .{
                .data = try allocator.alignedAlloc(T, Align, len),
                .allocator = allocator,
            };
        }

        pub fn deinit(self: *@This()) void {
            self.allocator.free(self.data);
        }
    };
}

// GPU extension:
//   pub fn CudaMem(comptime T: type) type { ... }

// #######################################################################
//
//                            Tensors
//
// #######################################################################

// TensorImpl
// -----------------------------------------------------------------------

fn TensorImpl(comptime DeviceMem: type, comptime Layout: type) type {
    return struct {
        const Self = @This();

        const ElemType = DeviceMem.ElemType;

        mem: refs.Ref(DeviceMem), // shared refcounted reference
        offset: usize = 0,
        layout: Layout,

        fn size(self: *const Self) usize {
            var count: usize = 1;
            for (self.layout.shape[0..self.layout.rank]) |dim| {
                count *= dim;
            }
            return count;
        }

        fn deinit(self: *Self) void {
            self.mem.release();
        }
    };
}

// Tensor
// -----------------------------------------------------------------------

pub const Tensor = struct {
    dtype: Dtype,
    impl: *anyopaque,
    vtable: *const VTable,

    const VTable = struct {
        shape: *const fn (*anyopaque) []const usize,
        strides: *const fn (*anyopaque) []const usize,
        offset: *const fn (*anyopaque) usize,
    };

    fn Delegate(comptime Impl: type) type {
        return struct {
            fn shape(ctx: *anyopaque) []const usize {
                const self: *Impl = @ptrCast(@alignCast(ctx));
                return self.layout.shape[0..self.layout.rank];
            }

            fn strides(ctx: *anyopaque) []const usize {
                const self: *Impl = @ptrCast(@alignCast(ctx));
                return self.layout.strides[0..self.layout.rank];
            }

            fn offset(ctx: *anyopaque) usize {
                const self: *Impl = @ptrCast(@alignCast(ctx));
                return self.offset;
            }
        };
    }

    // Constructors
    pub fn implBy(impl: anytype) Tensor {
        // *TensorImpl(CpuMem(f32), LayoutBasic)
        // --> @typeInfo(@TypeOf(impl)): .pointer { .size, .alignment, .address_space, .child }
        const Impl = @typeInfo(@TypeOf(impl)).pointer.child;
        const delegate = Delegate(Impl);
        const vtable = VTable{
            .shape = delegate.shape,
            .strides = delegate.strides,
            .offset = delegate.offset,
        };
        return .{
            .dtype = dtypeFromElementType(Impl.ElemType),
            .impl = @as(*anyopaque, @ptrCast(impl)),
            .vtable = &vtable,
        };
    }

    // Metadata accessors
    pub fn shape(self: *const Tensor) []const usize {
        return self.vtable.shape(self.impl);
    }

    pub fn strides(self: *const Tensor) []const usize {
        return self.vtable.strides(self.impl);
    }

    pub fn offset(self: *const Tensor) usize {
        return self.vtable.offset(self.impl);
    }
};
