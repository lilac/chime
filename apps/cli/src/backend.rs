//! `--backend`: run-time choice of the neural compute engine, shared by every command that
//! loads a reranker (`decode`, `eval`, `bench`).
//!
//! Engines are compiled in by cargo features of this crate (`mlx` = Apple Silicon Metal, the
//! default; `candle` = portable, CPU everywhere and Metal on Apple Silicon; `reference` = the
//! dense-f32 test oracle) and chosen per run with `--backend`, so one binary built with several
//! of them can A/B two engines on the same data. A backend that is not compiled in is rejected
//! with an error that names what is available; it is never substituted by another one.

use chime_neural::{BackendVisitor, NeuralBackend, visit_backend};
use chime_nn::{Backend, BackendKind, NnError};

/// Footer of `chime --help`: how engines are selected at build time and at run time.
pub const BACKEND_HELP: &str = "\
Compute backends (commands `decode`, `eval` and `bench` take `--backend <KIND>`):
  mlx        Apple Silicon Metal through MLX; the default build (`cargo build -p chime-cli`)
  candle     portable engine, CPU everywhere and Metal on Apple Silicon: no MLX, no Xcode, no
             mlx.metallib (`cargo build -p chime-cli --no-default-features --features candle`)
  reference  dense f32 test oracle for unquantized bundles such as `chime model-init-demo`; it
             cannot load the shipped packs (`--features reference`)
Add `--features candle` to the default build to carry both engines in one binary and A/B them with
`--backend`. `make BACKEND=candle <target>` selects the candle engine for the Makefile targets.";

/// The `--backend` option of the commands that load a neural reranker.
#[derive(Debug, Clone, Copy, clap::Args)]
pub struct BackendOpt {
    /// Compute backend of the neural engine: `mlx`, `candle` or `reference` (dense f32 test oracle
    /// for unquantized bundles such as `model-init-demo`). Defaults to the backend this binary was
    /// built with. A backend that is not compiled in (cargo features `mlx`, `candle`, `reference`)
    /// is rejected, never substituted.
    #[arg(long, value_name = "KIND", value_parser = parse_backend)]
    backend: Option<BackendKind>,
}

impl BackendOpt {
    /// The requested backend, or the one this binary was built with.
    pub fn kind(self) -> BackendKind {
        self.backend
            .unwrap_or(<chime_neural::DefaultBackend as Backend>::KIND)
    }
}

/// A visitor that does nothing: `visit_backend` succeeds exactly for the compiled-in engines.
struct Probe;

impl BackendVisitor for Probe {
    type Out = ();

    fn visit<B: NeuralBackend>(self) {}
}

/// Engines compiled into this binary, in the order `mlx`, `candle`, `reference`.
pub fn compiled_in() -> Vec<BackendKind> {
    [
        BackendKind::Mlx,
        BackendKind::Candle,
        BackendKind::Reference,
    ]
    .into_iter()
    .filter(|&kind| visit_backend(kind, Probe).is_ok())
    .collect()
}

/// Clap value parser of `--backend`: a known name of an engine that is compiled in.
fn parse_backend(raw: &str) -> Result<BackendKind, String> {
    let kind: BackendKind = raw.parse().map_err(|e: NnError| e.to_string())?;
    let available = compiled_in();
    if available.contains(&kind) {
        return Ok(kind);
    }
    let names: Vec<&str> = available.iter().map(|k| k.as_str()).collect();
    Err(format!(
        "the `{kind}` backend is not compiled into this binary (compiled in: {}); rebuild with \
         the cargo feature `{kind}` (see `chime --help`)",
        names.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_backend_is_always_compiled_in() {
        let default = <chime_neural::DefaultBackend as Backend>::KIND;
        assert!(compiled_in().contains(&default));
        assert_eq!(parse_backend(default.as_str()), Ok(default));
    }

    #[test]
    fn unknown_names_are_rejected_with_the_name_in_the_message() {
        assert!(parse_backend("cuda").is_err_and(|e| e.contains("cuda")));
    }

    #[test]
    fn an_engine_that_is_not_compiled_in_is_rejected_not_substituted() {
        for kind in [
            BackendKind::Mlx,
            BackendKind::Candle,
            BackendKind::Reference,
        ] {
            let parsed = parse_backend(kind.as_str());
            if compiled_in().contains(&kind) {
                assert_eq!(parsed, Ok(kind));
            } else {
                assert!(
                    parsed.is_err_and(|e| e.contains(kind.as_str()) && e.contains("compiled")),
                    "{kind} must be rejected by name"
                );
            }
        }
    }
}
