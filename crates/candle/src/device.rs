//! Device selection (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `default_device`, `select` and `set_force_cpu`. Metal is the default device on
//! Apple targets, CPU everywhere else; `ComputeDevice::Cpu` or `set_force_cpu` (the FFI
//! `set_cpu_mode` path) forces CPU.
