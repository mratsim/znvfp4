// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// This file implements a safetensors zero-copy abstraction

const std = @import("std");

pub const collections = @import("collections.zig");

// ############################################################
//
//                Error model
//
// ############################################################

pub const OffsetError = error{
    InvalidOffsets,
    InvalidTensorSize,
    DataSectionSizeMismatch,
};

pub const ParseError = error{
    HeaderTooLarge,
    InvalidHeaderLength,
    InvalidHeader,
    InvalidMetadata,
} || std.json.ParseError(std.json.Scanner);

// ############################################################
//
//                Public Datatypes
//
// ############################################################

const MAX_HEADER_SIZE = 100_000_000; // From hf/safetensors. Avoids attack vector via large memory request

/// Safetensor datatypes. In increasing alignment requirement
pub const ST_dtype = enum(u8) {
    BOOL,
    F4,      // MXF4 https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
    F6_E2M3, // MXF6 <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
    F6_E3M2, // MXF6 <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>_
    U8,
    I8,
    F8_E5M2, // FP8 <https://arxiv.org/pdf/2209.05433.pdf>_
    F8_E4M3, // FP8 <https://arxiv.org/pdf/2209.05433.pdf>_
    F8_E8M0, // MXFP8 / F8_E8M0 <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>_
    I16,
    U16,
    F16,     // Half-precision floating point
    BF16,    // Brain floating point
    I32,
    U32,
    F32,
    C64,     // Complex (2xF32)
    F64,
    I64,
    U64,

    pub fn byteSize(self: ST_dtype) usize {
        return switch (self) {
            .BOOL, .F4, .F6_E2M3, .F6_E3M2,
            .U8, .I8, .F8_E5M2, .F8_E4M3, .F8_E8M0 => 1,
            .I16, .U16, .F16, .BF16                => 2,
            .I32, .U32, .F32                       => 4,
            .C64, .F64, .I64, .U64                 => 8,
        };
    }
};

/// A single tensor information.
///
/// Endianness is assumed to be little endian.
/// Ordering is assumed to be 'C' (i.e. row-major, as opposed to Fortran col-major).
/// The dataOffsets are relative to the start of the `data` section.
/// They ignore the initial 8 bytes for headerSize + the actual header.
pub const TensorInfo = struct {
    dtype: ST_dtype,
    shape: []const usize,
    data_offsets: [2]usize,
};

/// A safetensor file loaded into memory.
/// Stores for each tensor:
///   * tensor names
///   * the type of the data
///   * the shape of the data
///   * start and (exclusive) stop offset of the tensor data relative to the data offset
pub const SafeTensor = struct {
    metadata: ?std.array_hash_map.String([]const u8),
    tensors: std.array_hash_map.String(TensorInfo),
    /// Offset of the data section in the file. Set after parsing.
    data_section_offset: usize,
    /// The mapping owned by this reader.
    mmap: std.Io.File.MemoryMap,
    /// Owns parsed header metadata (strings, shapes, map backing).
    arena: std.heap.ArenaAllocator,

    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
    ) !SafeTensor {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();

        // Note a memory map is independent of the file descriptor once created.
        // i.e. SafeTensor takes ownership of the mmap while the fd is closed.
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const stat = try file.stat(io);
        var mmap = try std.Io.File.MemoryMap.create(io, file, .{
            .len = @intCast(stat.size),
            .protection = .{ .read = true },
            .populate = false,
        });
        errdefer mmap.destroy(io);

        return parseMapped(&arena, mmap);
    }

    pub fn deinit(st: *SafeTensor, io: std.Io) void {
        st.mmap.destroy(io);
        st.arena.deinit();
    }

    pub fn getMmapView(st: *const SafeTensor, tensor_name: []const u8) ?[]const u8 {
        const info = st.tensors.get(tensor_name) orelse return null;
        const start = st.data_section_offset + info.data_offsets[0];
        const stop_ex = st.data_section_offset + info.data_offsets[1];
        return st.mmap.memory[start..stop_ex];
    }
};

// ############################################################
//
//                    Validation
//
// ############################################################

pub fn product(shape: []const usize) usize {
    if (shape.len == 0) {
        return 1;
    }
    var result: usize = 1;
    for (shape) |dim| {
        result *= dim;
    }
    return result;
}

/// Sanity checks for data offsets.
/// Assumes the tensors are sorted by ascending offsets.
/// Checks:
/// - Soundness
/// - Contiguity (not specified but enforced by reference impl)
/// - No overlap
/// - No incomplete reads or read past the file
fn validateOffsets(tensors: []const TensorInfo, data_section_size: usize) OffsetError!void {
    var cur: usize = 0;
    for (tensors) |info| {
        const start = info.data_offsets[0];
        const stop_ex = info.data_offsets[1];
        if (start != cur or start >= stop_ex) {
            return error.InvalidOffsets;
        }

        const numel = product(info.shape);
        const size = numel * info.dtype.byteSize();
        if (stop_ex - start != size) {
            return error.InvalidTensorSize;
        }

        cur = stop_ex;
    }

    if (cur != data_section_size) {
        return error.DataSectionSizeMismatch;
    }
}

// ############################################################
//
//                    Parsing
//
// ############################################################

const TensorEntry = struct {
    name: []const u8,
    info: TensorInfo,
};

const Header = struct {
    metadata: ?std.array_hash_map.String([]const u8) = null,
    entries: std.ArrayList(TensorEntry) = .empty,

    // Json auto-calls jsonParse
    pub fn jsonParse(
        allocator: std.mem.Allocator,
        source: anytype,
        options: std.json.ParseOptions,
    ) !@This() {
        if (try source.next() != .object_begin) {
            return error.UnexpectedToken;
        }

        var header: Header = .{};
        while (true) {
            const tok = try source.nextAllocMax(
                allocator,
                options.allocate.?,
                options.max_value_len.?,
            );
            switch (tok) {
                .object_end => break,
                inline .string, .allocated_string => |key| {
                    // .string if zero-copy slice
                    // .allocated_string if JSON has escape sequences that needed to be decoded
                    if (std.mem.eql(u8, key, "__metadata__")) {
                        const meta = try std.json.innerParse(
                            std.json.ArrayHashMap([]const u8),
                            allocator,
                            source,
                            options,
                        );
                        header.metadata = meta.map;
                    } else {
                        const info = try std.json.innerParse(
                            TensorInfo,
                            allocator,
                            source,
                            options,
                        );
                        try header.entries.append(allocator, .{
                            .name = key,
                            .info = info,
                        });
                    }
                },
                else => {
                    return error.UnexpectedToken;
                },
            }
        }
        return header;
    }
};

fn parseMapped(
    arena: *std.heap.ArenaAllocator,
    mmap: std.Io.File.MemoryMap,
) (ParseError || OffsetError)!SafeTensor {
    const allocator = arena.allocator();
    const memory = mmap.memory;

    if (memory.len < 8) {
        return error.InvalidHeaderLength;
    }

    const header_size: usize = @intCast(std.mem.readInt(u64, memory[0..8], .little));
    if (header_size > MAX_HEADER_SIZE) {
        return error.HeaderTooLarge;
    }

    if (header_size > memory.len - 8) {
        return error.InvalidHeaderLength;
    }

    const header = try std.json.parseFromSliceLeaky(
        Header,
        allocator,
        memory[8 .. 8 + header_size],
        .{},
    );

    const LessThanOffset = struct {
        fn lessThan(_: void, a: TensorEntry, b: TensorEntry) bool {
            return a.info.data_offsets[0] < b.info.data_offsets[0];
        }
    };

    std.mem.sort(
        TensorEntry,
        header.entries.items,
        {},
        LessThanOffset.lessThan,
    );

    var tensors: std.array_hash_map.String(TensorInfo) = .empty;
    for (header.entries.items) |entry| {
        try tensors.put(allocator, entry.name, entry.info);
    }

    const data_section_offset = 8 + header_size;
    const st: SafeTensor = .{
        .metadata = header.metadata,
        .tensors = tensors,
        .data_section_offset = data_section_offset,
        .mmap = mmap,
        .arena = arena.*,
    };

    try validateOffsets(st.tensors.values(), memory.len - data_section_offset);
    return st;
}
