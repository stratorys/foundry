use std::num::NonZeroU32;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULTIPLIER_1: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_MULTIPLIER_2: u64 = 0x94d0_49bb_1331_11eb;
const MAX_DRAW_COUNT: usize = 64;
const UNIT_SHIFT_BITS: u32 = 11;
const HIGH_WORD_SCALE: f64 = 4_294_967_296.0;
// 2^-53: a 53-bit integer times this value lies in [0, 1).
const UNIT_SCALE: f64 = 1.0 / 9_007_199_254_740_992.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
        }
    }

    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GOLDEN_GAMMA);
        let mixed = (self.state ^ self.state.wrapping_shr(30)).wrapping_mul(MIX_MULTIPLIER_1);
        let mixed = (mixed ^ mixed.wrapping_shr(27)).wrapping_mul(MIX_MULTIPLIER_2);
        mixed ^ mixed.wrapping_shr(31)
    }

    // Uniform in [0, 1) from the 53 high bits of one draw.
    pub fn unit_f64(&mut self) -> f64 {
        let bits = self.next_u64().wrapping_shr(UNIT_SHIFT_BITS);
        let high = u32::try_from(bits.wrapping_shr(32)).unwrap_or_default();
        let low = u32::try_from(bits & u64::from(u32::MAX)).unwrap_or_default();
        (f64::from(high) * HIGH_WORD_SCALE + f64::from(low)) * UNIT_SCALE
    }

    pub fn below(
        &mut self,
        bound: NonZeroU32,
    ) -> Option<u32> {
        let bound = u64::from(bound.get());
        let rejected_count = u64::MAX
            .checked_rem(bound)
            .and_then(|remainder| remainder.checked_add(1))
            .and_then(|remainder| remainder.checked_rem(bound))?;
        let max_accepted = u64::MAX.checked_sub(rejected_count)?;
        (0..MAX_DRAW_COUNT)
            .map(|_| self.next_u64())
            .find(|&draw| draw <= max_accepted)
            .and_then(|draw| draw.checked_rem(bound))
            .and_then(|draw| u32::try_from(draw).ok())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use crate::generate::rng::SplitMix64;

    #[test]
    fn split_mix_64_matches_the_reference_sequence() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(
            [rng.next_u64(), rng.next_u64(), rng.next_u64()],
            [
                0xe220_a839_7b1d_cdaf,
                0x6e78_9e6a_a1b9_65f4,
                0x06c4_5d18_8009_454f
            ],
            "first three outputs of seed 0"
        );
    }

    #[test]
    fn unit_draws_stay_in_the_half_open_unit_interval() {
        let mut rng = SplitMix64::new(7);
        let draws: Vec<f64> = (0..1_000).map(|_| rng.unit_f64()).collect();
        assert_eq!(
            draws
                .iter()
                .filter(|&&draw| !(0.0..1.0).contains(&draw))
                .count(),
            0,
            "every draw is in [0, 1)"
        );
    }

    #[test]
    fn a_bound_of_one_always_draws_zero() {
        let mut rng = SplitMix64::new(3);
        assert_eq!(
            [(); 4].map(|()| rng.below(NonZeroU32::MIN)),
            [Some(0); 4],
            "the only value below 1 is 0"
        );
    }
}
