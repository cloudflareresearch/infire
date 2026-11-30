use std::f32::consts::PI;

use infire_model_bundle::{ModelConfig, RopeScalingConfig, RopeScalingLLama3, RopeScalingYarn};

// TODO move to loader.cu
enum RotationSpeed {
    Low,
    Medium,
    High,
}

impl RotationSpeed {
    fn new(wave_len: f32, short_wave_len: f32, long_wave_len: f32) -> Self {
        if wave_len < short_wave_len {
            return RotationSpeed::High;
        }

        if wave_len > long_wave_len {
            return RotationSpeed::Low;
        }

        RotationSpeed::Medium
    }
}

pub(crate) fn compute_rope_factors(cfg: &ModelConfig) -> Vec<f32> {
    let rotary_dim = cfg.rotary_dim();

    let mut freqs = (0..rotary_dim)
        .step_by(2)
        .map(|head| 1.0f32 / cfg.rope_theta.powf(head as f32 / rotary_dim as f32))
        .collect::<Vec<_>>();

    match cfg.rope_scaling {
        Some(RopeScalingConfig::Llama3(scaling_cfg))
            if scaling_cfg.original_max_position_embeddings < cfg.max_position_embeddings =>
        {
            scale_freqs(&mut freqs, scaling_cfg);
        }
        Some(RopeScalingConfig::Yarn(scaling_cfg))
            if scaling_cfg.original_max_position_embeddings < cfg.max_position_embeddings =>
        {
            scale_freqs_yarn(&mut freqs, rotary_dim, cfg.rope_theta, scaling_cfg);
        }
        _ => {}
    }

    freqs
}

/// YaRN all-dimension attention-score multiplier, folded into the softmax
/// scale. Scaling both query and key contributes the squared `mscale_all_dim`
/// gain, independently of the rotary-amplitude ratio `mscale / mscale_all_dim`.
/// Returns `1.0` for models without active YaRN scaling.
pub(crate) fn rope_concentration_factor(cfg: &ModelConfig) -> f32 {
    match cfg.rope_scaling {
        Some(RopeScalingConfig::Yarn(scaling_cfg))
            if scaling_cfg.original_max_position_embeddings < cfg.max_position_embeddings =>
        {
            yarn_get_concentration_factor(&scaling_cfg)
        }
        _ => 1.0,
    }
}

fn scale_freqs(freqs: &mut [f32], cfg: RopeScalingLLama3) {
    let short_wave_len = cfg.original_max_position_embeddings as f32 / cfg.high_freq_factor;
    let long_wave_len = cfg.original_max_position_embeddings as f32 / cfg.low_freq_factor;
    let smooth_zone_size = cfg.high_freq_factor - cfg.low_freq_factor;

    for freq in freqs.iter_mut() {
        let wave_len = 2.0f32 * PI / *freq;
        let speed = RotationSpeed::new(wave_len, short_wave_len, long_wave_len);

        *freq = match speed {
            RotationSpeed::Low => *freq / cfg.factor,
            RotationSpeed::Medium if smooth_zone_size > 0.0f32 => {
                smooth(*freq, wave_len, smooth_zone_size, cfg)
            }
            RotationSpeed::Medium | RotationSpeed::High => *freq,
        }
    }
}

fn smooth(freq: f32, wave_len: f32, smooth_zone_size: f32, cfg: RopeScalingLLama3) -> f32 {
    let smooth_zone_dist =
        cfg.original_max_position_embeddings as f32 / wave_len - cfg.low_freq_factor;

    let ratio = smooth_zone_dist / smooth_zone_size;

    (1.0f32 - ratio) * freq / cfg.factor + ratio * freq
}

fn scale_freqs_yarn(freqs: &mut [f32], head_dim: usize, rope_theta: f32, cfg: RopeScalingYarn) {
    let (low, high) = yarn_find_correction_range(
        cfg.beta_fast,
        cfg.beta_slow,
        head_dim,
        rope_theta,
        cfg.original_max_position_embeddings,
    );

    for (i, freq) in freqs.iter_mut().enumerate() {
        let inv_freq_extrapolation = *freq;
        let inv_freq_interpolation = *freq / cfg.factor;
        let ramp = yarn_linear_ramp_mask(low, high, i);
        let inv_freq_mask = 1.0 - ramp;

        *freq =
            inv_freq_interpolation * (1.0 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask;
    }
}

fn yarn_find_correction_dim(
    num_rotations: f32,
    dim: usize,
    base: f32,
    max_position_embeddings: usize,
) -> f32 {
    (dim as f32 * (max_position_embeddings as f32 / (num_rotations * 2.0 * PI)).ln())
        / (2.0 * base.ln())
}

fn yarn_find_correction_range(
    beta_fast: f32,
    beta_slow: f32,
    dim: usize,
    base: f32,
    max_position_embeddings: usize,
) -> (f32, f32) {
    let low = yarn_find_correction_dim(beta_fast, dim, base, max_position_embeddings);
    let high = yarn_find_correction_dim(beta_slow, dim, base, max_position_embeddings);
    let low = low.floor().max(0.0);
    let high = high.ceil().min((dim - 1) as f32);
    (low, high)
}

fn yarn_linear_ramp_mask(min: f32, max: f32, idx: usize) -> f32 {
    let max = if (max - min).abs() < 1e-6 {
        min + 0.001
    } else {
        max
    };
    let linear = (idx as f32 - min) / (max - min);
    linear.clamp(0.0, 1.0)
}

fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        return 1.0;
    }
    0.1 * mscale * scale.ln() + 1.0
}

fn yarn_get_concentration_factor(cfg: &RopeScalingYarn) -> f32 {
    let mscale = yarn_get_mscale(cfg.factor, cfg.mscale_all_dim);
    mscale * mscale
}
