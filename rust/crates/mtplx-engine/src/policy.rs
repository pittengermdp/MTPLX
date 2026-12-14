//! A per-request sampling policy the server owns, such as the
//! thinking-budget guard. The engine never knows what the policy is: at
//! each sampling point it asks how many coming positions are free of any
//! overlay, and samples a position whose answer is an overlay on its own,
//! drafting nothing past it. Every speculative row it verifies is then one
//! the policy promised is overlay-free, so speculation stays lossless.

/// A sparse change to one position's raw logits, as Python's
/// `penalty_overlay`: each value is subtracted from its id's logit before
/// temperature, top-k and top-p, so a positive value bans and a negative
/// one boosts. Repeated ids add up.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overlay(pub Vec<(i64, f32)>);

impl Overlay {
    /// Subtracts the overlay from `row`, a host copy of one position's raw
    /// logits.
    ///
    /// # Errors
    ///
    /// An id outside the row.
    pub fn apply(&self, row: &mut [f32]) -> Result<(), String> {
        for &(id, value) in &self.0 {
            let slot = usize::try_from(id)
                .ok()
                .and_then(|i| row.get_mut(i))
                .ok_or_else(|| format!("overlay id {id} is outside the vocabulary"))?;
            *slot -= value;
        }
        Ok(())
    }
}

/// What a request's policy says about the positions from `tokens.len()` on.
#[derive(Debug, Clone, PartialEq)]
pub enum Steer {
    /// The next `n` positions (at least 1; `usize::MAX` for the rest of the
    /// request) need no overlay.
    Free(usize),
    /// Position `tokens.len()` needs this overlay. The engine samples it on
    /// its own and verifies no draft past it.
    Overlay(Overlay),
}

/// A per-request sampling policy.
pub trait TokenPolicy: Send {
    /// Called on the engine thread before each position (one-token lanes)
    /// or round (speculative lanes), with every token generated so far (not
    /// the prompt, stop ids included). After `Free(n)` the engine samples at
    /// most `n` positions before asking again; after `Overlay` it samples
    /// exactly one. It is asked exactly once per position while it answers
    /// `Overlay`.
    fn steer(&mut self, tokens: &[i64]) -> Steer;
}

#[cfg(test)]
mod tests {
    use super::Overlay;

    #[test]
    fn an_overlay_subtracts_and_repeats_add_up() {
        let mut row = [1.0f32, 2.0, 3.0];
        Overlay(vec![(0, -1e4), (2, 1e4), (2, 1.0)])
            .apply(&mut row)
            .unwrap();
        assert_eq!(
            row.map(f32::to_bits),
            [10_001.0f32, 2.0, 3.0 - 10_001.0].map(f32::to_bits)
        );
        assert!(Overlay(vec![(3, 1.0)]).apply(&mut row).is_err());
        assert!(Overlay(vec![(-1, 1.0)]).apply(&mut row).is_err());
    }
}
