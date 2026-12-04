//! Defines the `chime_mlx` cfg: "the `mlx` feature is on AND the target can actually host MLX".
//!
//! `cfg(chime_mlx)` alone is not enough: `cargo ... --all-features` on Linux switches the
//! feature on although `mlx-rs` / `chime-mlx` are Apple-only dependencies and therefore absent from
//! the graph. Source files gate on `chime_mlx` instead, so no file repeats
//! `all(chime_mlx, target_vendor = "apple")`.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(chime_mlx)");
    let apple = std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple");
    if apple && std::env::var_os("CARGO_FEATURE_MLX").is_some() {
        println!("cargo::rustc-cfg=chime_mlx");
    }
}
