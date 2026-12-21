// ZNVFP4
// Copyright (c) 2026 Mamy André-Ratsimbazafy

pub const Model = struct {
    impl: *anyopaque,
    vtable: *const VTable,

    const VTable = struct {
        deinit: *const fn (*anyopaque) void,
    };

    fn Delegate(comptime Impl: type) type {
        return struct {
            fn deinit(ctx: *anyopaque) void {
                const self: *Impl = @ptrCast(@alignCast(ctx));
                self.deinit();
            }
        };
    }

    pub fn implBy(impl: anytype) Model {
        const Impl = @typeInfo(@TypeOf(impl)).pointer.child;
        const delegate = Delegate(Impl);
        const vtable = VTable{
            .deinit = delegate.deinit,
        };
        return .{
            .impl = @as(*anyopaque, @ptrCast(impl)),
            .vtable = &vtable,
        };
    }

    pub fn deinit(self: *Model) void {
        self.vtable.deinit(self.impl);
    }
};
