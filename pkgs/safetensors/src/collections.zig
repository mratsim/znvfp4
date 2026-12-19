// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// Safetensors collection: a tensor-keyed index over one checkpoint.

const std = @import("std");
const safetensors = @import("safetensors.zig");

// #######################################################################
//
//              Safetensors collection over a checkpoint
//
// #######################################################################

const DefaultIndexName = "model.safetensors.index.json";

const IndexMetadata = struct {
    total_size: u64, // Note: some models are serialized with sizes with a trailing .0 like 100.0 and wouldn't parse.
};

const CheckpointIndex = struct {
    metadata: IndexMetadata,
    weight_map: std.json.ArrayHashMap([]const u8),
};

pub const CollectionError = error{
    IndexFileNotFound,
    InvalidIndexFile,
    InvalidFilePath,
    TensorMissingFromFile,
    DuplicateTensor,
    NoSafetensorsFiles,
};

pub const SafetensorsCollection = struct {
    weight_map: std.array_hash_map.String([]const u8),
    files: std.array_hash_map.String(safetensors.SafeTensor),
    arena: std.heap.ArenaAllocator,

    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
    ) !SafetensorsCollection {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const alloc = arena.allocator();

        var weight_map: std.array_hash_map.String([]const u8) = .empty;
        var files: std.array_hash_map.String(safetensors.SafeTensor) = .empty;
        errdefer { for (files.values()) |*st| st.deinit(io); }

        const cwd = std.Io.Dir.cwd();
        const dir = try cwd.openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        const index_path = try std.fs.path.join(alloc, &.{ path, DefaultIndexName });
        const index_stat = cwd.statFile(io, index_path, .{}) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };

        // Index file in directory (default: "model.safetensors.index.json")
        // -----------------------------------------------------------------
        if (index_stat) |stat| {
            if (stat.kind != .file) {
                return error.InvalidIndexFile;
            }

            const index_bytes = try cwd.readFileAlloc(io, index_path, alloc, .unlimited);
            const index = try std.json.parseFromSliceLeaky(
                CheckpointIndex,
                alloc,
                index_bytes,
                .{ .ignore_unknown_fields = true },
            );

            weight_map = index.weight_map.map;
            for (weight_map.keys(), weight_map.values()) |tensor_name, file_name| {
                if (!isDirectChildPath(file_name)) {
                    return error.InvalidFilePath;
                }

                const file_st = files.getPtr(file_name) orelse blk: {
                    // `files`: file_name => SafeTensor
                    // if `files` misses `file_name`
                    const file_path = try std.fs.path.join(alloc, &.{ path, file_name });
                    // open and add it to `files`
                    var st = try safetensors.SafeTensor.open(allocator, io, file_path);
                    {
                        errdefer st.deinit(io);
                        try files.put(alloc, file_name, st);
                    }
                    // then get it from `files`
                    break :blk files.getPtr(file_name).?;
                };
                if (!file_st.tensors.contains(tensor_name)) {
                    return error.TensorMissingFromFile;
                }
            }

            return .{
                .weight_map = weight_map,
                .files = files,
                .arena = arena,
            };
        }

        // No index file in directory (default: "model.safetensors.index.json")
        // --------------------------------------------------------------------
        // Unsupported at the moment
        return error.IndexFileNotFound;
    }

    pub fn deinit(view: *SafetensorsCollection, io: std.Io) void {
        for (view.files.values()) |*st| st.deinit(io);
        view.arena.deinit();
    }

    pub fn getMmapView(
        view: *const SafetensorsCollection,
        tensor_name: []const u8,
    ) ?[]const u8 {
        const file_name = view.weight_map.get(tensor_name) orelse return null;
        const file = view.files.get(file_name) orelse return null;
        return file.getMmapView(tensor_name);
    }
};

/// Validates that a `filename` refers to a file in the checkpoint directory
fn isDirectChildPath(file_name: []const u8) bool {
    if (file_name.len == 0) {
        return false;
    }
    if (std.mem.findScalar(u8, file_name, '/') != null or std.mem.findScalar(u8, file_name, '\\') != null) {
        return false;
    }
    if (file_name.len >= 2 and file_name[1] == ':' and std.ascii.isAlphabetic(file_name[0])) {
        return false;
    }
    if (std.mem.eql(u8, file_name, ".") or std.mem.eql(u8, file_name, "..")) {
        return false;
    }
    return true;
}
