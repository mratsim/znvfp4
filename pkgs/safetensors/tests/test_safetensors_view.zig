// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Safetensors fixture tests (views)
//
// Run from repo root:
//   zig test --dep safetensors -Mroot=pkgs/safetensors/tests/test_safetensors_view.zig -Msafetensors=pkgs/safetensors/src/safetensors.zig

const std = @import("std");
const safetensors = @import("safetensors");

const Pattern = enum {
    gradient,
    alternating,
    repeating,

    fn value(self: Pattern, index: usize) u64 {
        return switch (self) {
            .gradient => index,
            .alternating => index % 2,
            .repeating => (index % 10) + 1,
        };
    }

    fn generateTensor(
        self: Pattern,
        allocator: std.mem.Allocator,
        shape: []const usize,
        dtype: safetensors.ST_dtype,
    ) ![]u8 {
        const numel = safetensors.product(shape);
        const values = try allocator.alloc(u64, numel);
        defer allocator.free(values);
        for (0..numel) |index| {
            values[index] = self.value(index);
        }
        return encodeTensor(allocator, dtype, values);
    }
};

const patterns = [_]Pattern{ .gradient, .alternating, .repeating };

const DtypeSpec = struct {
    name: []const u8,
    dtype: safetensors.ST_dtype,
};

const tested_dtypes = [_]DtypeSpec{
    .{ .name = "F64", .dtype = .F64 },
    .{ .name = "F32", .dtype = .F32 },
    .{ .name = "F16", .dtype = .F16 },
    .{ .name = "I64", .dtype = .I64 },
    .{ .name = "I32", .dtype = .I32 },
    .{ .name = "I16", .dtype = .I16 },
    .{ .name = "I8", .dtype = .I8 },
    .{ .name = "U8", .dtype = .U8 },
};

const ShapeSpec = struct {
    dims: []const usize,
    suffix: []const u8,
};

const shapes = [_]ShapeSpec{
    .{ .dims = &.{8}, .suffix = "8" },
    .{ .dims = &.{4, 4}, .suffix = "4x4" },
    .{ .dims = &.{2, 3, 4}, .suffix = "2x3x4" },
    .{ .dims = &.{3, 2, 2, 2}, .suffix = "3x2x2x2" },
};

const fixtures_dir = "pkgs/safetensors/tests/fixtures";

fn fixturePath(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    return std.fs.path.join(allocator, &.{ fixtures_dir, name });
}

fn bf16FromInt(n: u64) u16 {
    const f: f32 = @floatFromInt(n);
    const bits: u32 = @bitCast(f);
    const lsb: u32 = (bits >> 16) & 1;
    return @intCast((bits + 0x7FFF + lsb) >> 16);
}

/// Serialize u64 Tensor to dtype Tensor
fn encodeTensor(
    allocator: std.mem.Allocator,
    dtype: safetensors.ST_dtype,
    values: []const u64,
) ![]u8 {
    const elem_size = dtype.byteSize();
    const result = try allocator.alloc(u8, values.len * elem_size);

    for (values, 0..) |value, index| {
        const offset = index * elem_size;
        switch (dtype) {
            .F64 => std.mem.writeInt(u64, result[offset..][0..8], @as(u64, @bitCast(@as(f64, @floatFromInt(value)))), .little),
            .F32 => std.mem.writeInt(u32, result[offset..][0..4], @as(u32, @bitCast(@as(f32, @floatFromInt(value)))), .little),
            .F16 => std.mem.writeInt(u16, result[offset..][0..2], @as(u16, @bitCast(@as(f16, @floatFromInt(value)))), .little),
            .BF16 => std.mem.writeInt(u16, result[offset..][0..2], bf16FromInt(value), .little),
            .I64 => std.mem.writeInt(u64, result[offset..][0..8], @as(u64, @bitCast(@as(i64, @intCast(value)))), .little),
            .I32 => std.mem.writeInt(u32, result[offset..][0..4], @as(u32, @bitCast(@as(i32, @intCast(value)))), .little),
            .I16 => std.mem.writeInt(u16, result[offset..][0..2], @as(u16, @bitCast(@as(i16, @intCast(value)))), .little),
            .I8 => std.mem.writeInt(u8, result[offset..][0..1], @as(u8, @bitCast(@as(i8, @intCast(value)))), .little),
            .U8 => std.mem.writeInt(u8, result[offset..][0..1], @intCast(value), .little),
            else => unreachable,
        }
    }

    return result;
}

fn powInt(base: usize, exponent: usize) u64 {
    var result: u64 = 1;
    for (0..exponent) |_| {
        result *= base;
    }
    return result;
}

fn genShiftedVandermonde5x5(
    allocator: std.mem.Allocator,
    dtype: safetensors.ST_dtype,
) ![]u8 {
    // Generate 5x5 shifted Vandermonde matrix: v[i, j] = i^(j+1)
    // [[   1    1    1    1    1]
    //  [   2    4    8   16   32]
    //  [   3    9   27   81  243]
    //  [   4   16   64  256 1024]
    //  [   5   25  125  625 3125]]
    var values: [25]u64 = undefined;
    for (0..5) |row| {
        for (0..5) |col| {
            values[row * 5 + col] = powInt(row + 1, col + 1);
        }
    }
    return encodeTensor(allocator, dtype, &values);
}

test "vandermonde single fixture test (view)" {
    const fixture_path = try fixturePath(std.testing.allocator, "vandermonde.safetensors");
    defer std.testing.allocator.free(fixture_path);

    var st = try safetensors.SafeTensor.open(std.testing.allocator, std.testing.io, fixture_path);
    defer st.deinit(std.testing.io);

    const key = "F64_vandermonde_5x5";
    const info = st.tensors.get(key) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(safetensors.ST_dtype.F64, info.dtype);
    try std.testing.expectEqualSlices(usize, &.{ 5, 5 }, info.shape);

    const expected = try genShiftedVandermonde5x5(std.testing.allocator, info.dtype);
    defer std.testing.allocator.free(expected);
    const view = st.getMmapView(key) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u8, expected, view);
}

test "vandermonde BF16 fixture test (view)" {
    const fixture_path = try fixturePath(std.testing.allocator, "vandermonde.safetensors");
    defer std.testing.allocator.free(fixture_path);

    var st = try safetensors.SafeTensor.open(std.testing.allocator, std.testing.io, fixture_path);
    defer st.deinit(std.testing.io);

    const key = "BF16_vandermonde_5x5";
    const info = st.tensors.get(key) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(safetensors.ST_dtype.BF16, info.dtype);
    try std.testing.expectEqualSlices(usize, &.{ 5, 5 }, info.shape);

    const expected = try genShiftedVandermonde5x5(std.testing.allocator, info.dtype);
    defer std.testing.allocator.free(expected);
    const view = st.getMmapView(key) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u8, expected, view);
}

test "open python-generated safetensor fixtures (view)" {
    const fixture_path = try fixturePath(std.testing.allocator, "fixtures.safetensors");
    defer std.testing.allocator.free(fixture_path);

    var st = try safetensors.SafeTensor.open(std.testing.allocator, std.testing.io, fixture_path);
    defer st.deinit(std.testing.io);

    var count: usize = 0;
    for (tested_dtypes) |dtype_spec| {
        for (patterns) |pattern| {
            for (shapes) |shape_spec| {
                var key_buf: [64]u8 = undefined;
                const key = try std.fmt.bufPrint(
                    &key_buf,
                    "{s}_{s}_{s}",
                    .{ dtype_spec.name, @tagName(pattern), shape_spec.suffix },
                );

                const info = st.tensors.get(key) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqual(dtype_spec.dtype, info.dtype);
                try std.testing.expectEqualSlices(usize, shape_spec.dims, info.shape);

                const expected = try pattern.generateTensor(std.testing.allocator, shape_spec.dims, info.dtype);
                defer std.testing.allocator.free(expected);
                const view = st.getMmapView(key) orelse return error.TestUnexpectedResult;
                try std.testing.expectEqualSlices(u8, expected, view);
                count += 1;
            }
        }
    }

    try std.testing.expectEqual(@as(usize, patterns.len * shapes.len * tested_dtypes.len), count);
}
