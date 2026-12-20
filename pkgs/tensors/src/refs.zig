// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

// C++ `shared_ptr, Nim `ref`, Rust `Rc`
//
// This is necessary to have deterministic buffer releases
// as Tensors can hold up to terabytes of memory
// and we need to reuse memory as much as possible and free it as fast as possible.
// Especially on GPU.
//
// Furthermore, every single tensor library has reference semantics

const std = @import("std");

pub fn Ref(comptime T: type) type {
    const Rc = struct {
        refcount: std.atomic.Value(usize),
        value: T,
        self_allocator: std.mem.Allocator,
    };

    return struct {
        const Self = @This();
        ref: *Rc, // **Pointer** to refcount + value

        pub fn init(allocator: std.mem.Allocator, value: T) !Self {
            const ref = try allocator.create(Rc);
            ref.* = .{
                .refcount = std.atomic.Value(usize).init(1),
                .value = value,
                .self_allocator = allocator,
            };
            return .{ .ref = ref };
        }

        pub fn incref(self: Self) Self {
            _ = self.ref.refcount.fetchAdd(1, .monotonic); // monotonic is "relaxed" semantics
            return .{ .ref = self.ref };
        }

        pub fn decref(self: *Self) void {
            if (self.ref.refcount.fetchSub(1, .acq_rel) == 1) {
                self.ref.value.deinit(); // duck-typed
                self.ref.self_allocator.destroy(self.ref);
            }
        }
    };
}
