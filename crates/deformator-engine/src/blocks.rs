use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::module::linear;
use burn::tensor::Tensor;
use deformator_pt::BandSpec;

use crate::EngineError;
use crate::layers::{ResidualAttention, ResidualMLP};
use crate::sparse::BandSplitUp;
use crate::weights::WeightLoader;

/// `JointFusionLayer` (`deformer/model/blocks.py:244-274`).
pub struct JointFusionLayer {
    attn: ResidualAttention,
    mlp: ResidualMLP,
    proj_w: Tensor<2>,
    proj_b: Tensor<1>,
}

impl JointFusionLayer {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        channels: usize,
        n_time: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            attn: ResidualAttention::load(
                loader,
                &format!("{prefix}.attn"),
                channels,
                2,
                n_time,
            )?,
            mlp: ResidualMLP::load(loader, &format!("{prefix}.mlp"))?,
            proj_w: loader.load_linear_weight(&format!("{prefix}.proj.weight"))?,
            proj_b: loader.load_1d(&format!("{prefix}.proj.bias"))?,
        })
    }

    /// `x, skip [B, C, Fr, T] -> [B, C, Fr, T]`.
    pub fn forward(&self, x: Tensor<4>, skip: Tensor<4>) -> Tensor<4> {
        let [b, c, fr, t] = x.dims();
        // Process each batch item (each slot) independently to keep peak VRAM small.
        if b > 1 {
            let mut outs = Vec::with_capacity(b);
            for i in 0..b {
                let xi = x.clone().slice([i..i + 1, 0..c, 0..fr, 0..t]);
                let si = skip.clone().slice([i..i + 1, 0..c, 0..fr, 0..t]);
                outs.push(self.fuse_single(xi, si, 1, c, fr, t));
            }
            return Tensor::cat(outs, 0);
        }
        self.fuse_single(x, skip, b, c, fr, t)
    }

    fn fuse_single(
        &self,
        x: Tensor<4>,
        skip: Tensor<4>,
        b: usize,
        c: usize,
        fr: usize,
        t: usize,
    ) -> Tensor<4> {
        let stacked = Tensor::<4>::stack::<5>(vec![x, skip], 1); // [B, 2, C, Fr, T]
        let h = stacked
            .permute([0, 3, 1, 4, 2])
            .reshape([b * fr, 2 * t, c]);
        let h = self.mlp.forward(self.attn.forward(h)); // [B*Fr, 2T, C]
        let h = h
            .reshape([b * fr, 2, t, c])
            .permute([0, 2, 1, 3])
            .reshape([b * fr, t, 2 * c]);
        linear(h, self.proj_w.clone(), Some(self.proj_b.clone()))
            .reshape([b, fr, t, c])
            .permute([0, 3, 1, 2])
    }
}

/// One De-Mix layer over K slot streams (`deformer/model/blocks.py:277-294`).
pub struct AxialJointBlock {
    time_attn: ResidualAttention,
    freq_attn: ResidualAttention,
    mlp: ResidualMLP,
}

impl AxialJointBlock {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        dim: usize,
        n_slots: usize,
        n_freq: usize,
        n_time: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            time_attn: ResidualAttention::load(
                loader,
                &format!("{prefix}.time_attn"),
                dim,
                n_slots,
                n_time,
            )?,
            freq_attn: ResidualAttention::load(
                loader,
                &format!("{prefix}.freq_attn"),
                dim,
                n_slots,
                n_freq,
            )?,
            mlp: ResidualMLP::load(loader, &format!("{prefix}.mlp"))?,
        })
    }

    /// `x [B, K, Fr, T, C] -> [B, K, Fr, T, C]`.
    pub fn forward(&self, x: Tensor<5>) -> Tensor<5> {
        let [b, k, fr, t, c] = x.dims();
        let h = self
            .time_attn
            .forward(x.permute([0, 2, 1, 3, 4]).reshape([b * fr, k * t, c]));
        let x = h.reshape([b, fr, k, t, c]).permute([0, 2, 1, 3, 4]);
        let h = self
            .freq_attn
            .forward(x.permute([0, 3, 1, 2, 4]).reshape([b * t, k * fr, c]));
        let x = h.reshape([b, t, k, fr, c]).permute([0, 2, 3, 1, 4]);
        self.mlp.forward(x)
    }
}

/// `DeMixBottleneck` (`deformer/model/blocks.py:296-339`).
pub struct DeMixBottleneck {
    n_slots: usize,
    width: usize,
    expand_w: Tensor<2>,
    expand_b: Tensor<1>,
    embed: Tensor<5>,        // [1, K, 1, 1, width]
    affine_scale: Tensor<5>, // [1, K, 1, 1, C]
    affine_shift: Tensor<5>, // [1, K, 1, 1, C]
    blocks: Vec<AxialJointBlock>,
    contract_w: Tensor<2>,
    contract_b: Tensor<1>,
}

impl DeMixBottleneck {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        n_slots: usize,
        width: usize,
        n_freq: usize,
        n_time: usize,
        n_layers: usize,
    ) -> Result<Self, EngineError> {
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(AxialJointBlock::load(
                loader,
                &format!("{prefix}.blocks.{i}"),
                width,
                n_slots,
                n_freq,
                n_time,
            )?);
        }
        Ok(Self {
            n_slots,
            width,
            expand_w: loader.load_linear_weight(&format!("{prefix}.expand.weight"))?,
            expand_b: loader.load_1d(&format!("{prefix}.expand.bias"))?,
            embed: loader
                .load_4d(&format!("{prefix}.embed"))?
                .unsqueeze_dim::<5>(0),
            affine_scale: loader
                .load_4d(&format!("{prefix}.affine_scale"))?
                .unsqueeze_dim::<5>(0),
            affine_shift: loader
                .load_4d(&format!("{prefix}.affine_shift"))?
                .unsqueeze_dim::<5>(0),
            blocks,
            contract_w: loader.load_linear_weight(&format!("{prefix}.contract.weight"))?,
            contract_b: loader.load_1d(&format!("{prefix}.contract.bias"))?,
        })
    }

    /// `x [B, C, Fr, T] -> per-slot latents [B, K, Fr, T, C]`.
    pub fn forward<F>(
        &self,
        x: Tensor<4>,
        cancel: Option<&AtomicBool>,
        mut on_block: F,
    ) -> Result<Tensor<5>, EngineError>
    where
        F: FnMut(usize, usize),
    {
        let [b, _c, fr, t] = x.dims();
        let h = linear(
            x.permute([0, 2, 3, 1]),
            self.expand_w.clone(),
            Some(self.expand_b.clone()),
        )
        .reshape([b, fr, t, self.n_slots, self.width])
        .permute([0, 3, 1, 2, 4])
            + self.embed.clone();

        let total = self.blocks.len();
        let mut h = h;
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    return Err(EngineError::Cancelled);
                }
            }
            on_block(i + 1, total);
            h = block.forward(h);
            let _ = h.device().sync();
        }

        let contracted = linear(h, self.contract_w.clone(), Some(self.contract_b.clone()));
        Ok(contracted * self.affine_scale.clone() + self.affine_shift.clone())
    }
}

/// `PerSlotReadout` (`deformer/model/blocks.py:342-365`).
pub struct PerSlotReadout {
    slots: Vec<BandSplitUp>,
}

impl PerSlotReadout {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        bands: &[BandSpec],
        n_slots: usize,
    ) -> Result<Self, EngineError> {
        let mut slots = Vec::with_capacity(n_slots);
        for k in 0..n_slots {
            slots.push(BandSplitUp::load(
                loader,
                &format!("{prefix}.slots.{k}"),
                bands,
            )?);
        }
        Ok(Self { slots })
    }

    /// Decode one specific slot `slot_idx` (`x [B, Cin, Fr', T] -> [B, Cout, Fr, T]`).
    pub fn forward_slot(
        &self,
        slot_idx: usize,
        x: Tensor<4>,
        sizes: &[usize],
        sizes_out: &[usize],
    ) -> Tensor<4> {
        self.slots[slot_idx].forward(x, sizes, sizes_out)
    }
}
