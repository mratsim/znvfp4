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

pub const bf16 = @import("bf16.zig").bf16;
pub const fp32_to_bf16 = @import("bf16.zig").fp32_to_bf16;

fn dtypeFromElementType(comptime T: type) Dtype {
    return switch (T) {
        f16 => .kFp16,
        bf16 => .kBf16,
        f32 => .kFp32,
        else => @compileError("unsupported tensor element type"),
    };
}

// Layouts
// -----------------------------------------------------------------------

const MAX_RANK = 5;

pub fn product(shape: []const usize) usize {
    var result: usize = 1;
    for (shape) |dim| {
        result *= dim;
    }
    return result;
}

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
        self_allocator: std.mem.Allocator, // TensorImpl is a reference.

        fn size(self: *const Self) usize {
            return product(self.layout.shape[0..self.layout.rank]);
        }

        fn deinit(self: *Self) void {
            self.mem.decref();
            self.self_allocator.destroy(self);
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
        deinit: *const fn (*anyopaque) void,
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

            fn deinit(ctx: *anyopaque) void {
                const self: *Impl = @ptrCast(@alignCast(ctx));
                self.deinit();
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
            .deinit = delegate.deinit,
        };
        return .{
            .dtype = dtypeFromElementType(Impl.ElemType),
            .impl = @as(*anyopaque, @ptrCast(impl)),
            .vtable = &vtable,
        };
    }

    pub fn deinit(self: *Tensor) void {
        self.vtable.deinit(self.impl);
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

pub fn tensor(engine: anytype, data: anytype, shape: []const usize) !Tensor {
    const T = std.meta.Elem(@TypeOf(data));
    const values: []const T = data;

    const layout = try LayoutBasic.init(shape);
    const numel = product(shape);
    if (values.len != numel) {
        return error.InvalidDataLength;
    }

    const mem = try engine.alloc(T, numel);
    const DeviceMem = @TypeOf(mem);
    const mem_ref = try refs.Ref(DeviceMem).init(engine.allocator, mem);

    @memcpy(mem.data, values);

    const Impl = TensorImpl(DeviceMem, LayoutBasic);
    const implRef = try engine.allocator.create(Impl);
    implRef.* = .{
        .mem = mem_ref,
        .layout = layout,
        .self_allocator = engine.allocator,
    };

    return Tensor.implBy(implRef);
}
