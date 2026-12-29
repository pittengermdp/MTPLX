//! Sparse mixture of experts: mlx-lm's `Qwen3NextSparseMoeBlock`, the stock
//! path of `qwen4_exp.SparseMoeBlock`, with `SwitchGLU` over `gather_qmm`.

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_along_axis, take_axis};
use mtplx_mlx::mlx_rs::ops::{
    argpartition_axis, argsort_axis, concatenate, sigmoid, softmax_axis, split_equal, sum_axis,
};
use mtplx_mlx::moe_grouped::{self, Down, Parts};
use mtplx_mlx::{
    FusedExperts, GroupedMoe, Lut4Half, Lut4Switch, QuantizedLinear, QuantizedSwitch, RoutePlan,
    RowStable, swiglu, tensor_units,
};

use crate::fused::Fused;
use crate::glue::{self, Projections};
use crate::hyper::Read;
use crate::moe_combine::Chunk;
use crate::weights::Weights;
use crate::{Error, Result};

/// `SwitchGLU` sorts token rows by expert once a call routes this many rows.
const SORT_MIN_ROUTES: usize = 64;

/// A routed projection: affine (`QuantizedSwitchLinear`) or `lut4_lm`
/// (`Lut4SwitchLinear`). The Optimized-Speed pack mixes them in one block:
/// `lut4_lm` gate and up, and a `down_proj` that is `lut4_lm` in 21 of the
/// 40 layers and affine in the rest.
#[derive(Debug, Clone)]
pub enum ExpertSwitch {
    /// `weight`, `scales` and `biases`, run by `gather_qmm`.
    Affine(QuantizedSwitch),
    /// `lut4_weight`, `scales` and `hadamard_in_signs`.
    Lut4(Lut4Switch),
}

impl ExpertSwitch {
    /// The projection of `x` by the experts `indices`, as
    /// `SwitchLinear.__call__(x, indices, sorted_indices=sorted)`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes, and for a `lut4_lm` projection on
    /// a GPU without tensor units, whose kernel is not ported
    /// ([`Lut4Switch::forward`]).
    pub fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        match self {
            Self::Affine(switch) => Ok(switch.forward(x, indices, sorted)?),
            Self::Lut4(switch) => Ok(switch.forward(x, indices, sorted)?),
        }
    }

    /// `forward`, reporting whether the result carries a folded `OUT_H32`
    /// rotation. An affine projection never folds one, and only a paired
    /// `lut4_lm` module can.
    ///
    /// # Errors
    ///
    /// As [`ExpertSwitch::forward`].
    pub fn forward_folded(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
    ) -> Result<(Array, bool)> {
        let (y, folded, _) = self.forward_planned(x, indices, sorted, false)?;
        Ok((y, folded))
    }

    /// As [`ExpertSwitch::forward_folded`] and
    /// [`ExpertSwitch::forward_pre_rotated`], with the route ordering a `lut4_lm` call derived handed
    /// to the next call in the same block.
    ///
    /// `pre_rotated` reaches a down projection only behind a `true` fold report, exactly as the
    /// existing method does; `sorted` means the caller's indices are already in expert order, in which
    /// case there is no ordering to derive. An affine projection returns `None` because it sorts
    /// nothing, and the same indices given to a lut4 module that falls back to its float32 reference
    /// also yield `None`, so a block never carries a plan it did not use.
    ///
    /// # Errors
    ///
    /// As [`ExpertSwitch::forward`].
    pub fn forward_planned(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        self.forward_with_plan(x, indices, sorted, pre_rotated, None)
    }

    /// [`ExpertSwitch::forward_planned`], reusing a plan the block's previous call derived.
    ///
    /// # Errors
    ///
    /// As [`ExpertSwitch::forward`].
    pub fn forward_with_plan(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
        plan: Option<&RoutePlan>,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        match self {
            Self::Affine(switch) => Ok((switch.forward(x, indices, sorted)?, false, None)),
            // `?` rather than a bare call: the two crates define distinct `Error` types, and the
            // conversion is what every other arm here already relies on.
            Self::Lut4(switch) if pre_rotated => {
                Ok(switch.forward_pre_rotated_with_plan(x, indices, sorted, plan)?)
            }
            Self::Lut4(switch) => Ok(switch.forward_with_plan(x, indices, sorted, false, plan)?),
        }
    }

    /// `forward` for rows whose block-32 rotation the preceding launch folded
    /// into its own epilogue. Reach it only from a `true` report, which by
    /// construction means the preceding module was a paired `lut4_lm` switch and
    /// this one is the `down_proj` its spec was read from.
    ///
    /// # Errors
    ///
    /// As [`ExpertSwitch::forward`].
    pub fn forward_pre_rotated(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        match self {
            Self::Affine(switch) => Ok(switch.forward(x, indices, sorted)?),
            Self::Lut4(switch) => Ok(switch.forward_pre_rotated(x, indices, sorted)?),
        }
    }

    /// Take `down`'s input rotation into this module's epilogue when
    /// `_down_proj_h32_spec` allows it, leaving the module as it was when the
    /// spec declines.
    #[must_use]
    pub fn with_down_rotation(self, down: &Self) -> Self {
        let Self::Lut4(dp) = down else {
            return self;
        };
        match self {
            Self::Lut4(fused) => match fused.with_down_rotation(dp) {
                Some(folded) => Self::Lut4(folded),
                None => Self::Lut4(fused),
            },
            other @ Self::Affine(_) => other,
        }
    }

    /// The input signs of a `lut4_lm` projection that rotates its input.
    fn signs(&self) -> Option<&Array> {
        match self {
            Self::Affine(_) => None,
            Self::Lut4(switch) => switch.signs.as_ref(),
        }
    }

    /// Python's fused gate+up module for two `lut4_lm` halves, as
    /// `_fuse_gate_up_sanitize` builds it. `None` when either half is affine,
    /// which is the case Python runs as two separate projections.
    ///
    /// # Errors
    ///
    /// Fails when the halves rotate with different Hadamard blocks, or when
    /// [`Lut4Switch::paired_from`] refuses the halves.
    pub fn pair(module: &str, gate: &Self, up: &Self) -> Result<Option<Self>> {
        let (Self::Lut4(g), Self::Lut4(u)) = (gate, up) else {
            return Ok(None);
        };
        if g.hadamard_block != u.hadamard_block {
            return Err(Error::Config(format!(
                "{module}: gate_proj rotates in blocks of {}, up_proj in {}",
                g.hadamard_block, u.hadamard_block
            )));
        }
        let fused = Lut4Switch::paired_from(
            module,
            Lut4Half {
                weight: g.weight.clone(),
                scales: g.scales.clone(),
                signs: g.signs.clone(),
            },
            Lut4Half {
                weight: u.weight.clone(),
                scales: u.scales.clone(),
                signs: u.signs.clone(),
            },
            Some(g.group_size),
            g.hadamard_block,
        )?;
        Ok(Some(Self::Lut4(fused)))
    }
}

/// How one block computes `silu(gate) * up` for its routed experts.
///
/// Python's stock arm runs the two projections apart; its default for a
/// `lut4_lm` pack builds one fused `[gate | up]` buffer and takes the product in
/// the tile kernel's epilogue (`MTPLX_FUSED_GATE_UP`,
/// `_fuse_gate_up_sanitize`). Either way the down projection still rotates its
/// own input, so pairing changes only the gate/up launches.
enum GateUp {
    /// Two projections and an elementwise product: three launches.
    Apart {
        gate: ExpertSwitch,
        up: ExpertSwitch,
    },
    /// One fused buffer writing `out / 2` columns: a single launch, and no
    /// separate product.
    Paired(ExpertSwitch),
}

impl GateUp {
    /// `silu(gate) * up` for the rows of `x` at `indices`, and whether the
    /// product already carries `down_proj`'s block-32 rotation. The pair is
    /// `(product, false)` for every arm but a paired `lut4_lm` launch that
    /// folded the rotation into its epilogue.
    fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Result<(Array, bool)> {
        let (y, folded, _) = self.forward_planned(x, indices, sorted)?;
        Ok((y, folded))
    }

    /// `forward`, plus the route ordering its `lut4_lm` calls derived.
    ///
    /// Worth naming explicitly: in the unpaired arm the block sorted the same router indices **three**
    /// times -- gate, up and down each flattened and argsorted for themselves -- and one derivation now
    /// serves all three, because `up` takes the plan `gate` returned.
    fn forward_planned(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        match self {
            Self::Paired(fused) => fused.forward_planned(x, indices, sorted, false),
            Self::Apart { gate, up } => {
                let (gate, _, plan) = gate.forward_planned(x, indices, sorted, false)?;
                let (up, _, _) = up.forward_with_plan(x, indices, sorted, false, plan.as_ref())?;
                Ok((swiglu(&gate, &up)?, false, plan))
            }
        }
    }
}

/// One mixture-of-experts block: a router, 256 routed experts and a gated
/// shared expert.
pub struct SparseMoe {
    /// The router (`gate`) and the shared expert's gate/up projections: two
    /// parts (`router`, `[gate | up]` as Python's `_FusedGateUpMLP` builds
    /// them) when `MTPLX_FUSED_GATE_UP` is on, or three separate parts when it
    /// is off. They stay separate in production even where the measured
    /// glue's `MoeJoin` is on: Python always runs the router as its own
    /// `self.gate` call, and joining it with the shared expert into 1280 rows
    /// changes the router's prefill bits for 33 to 1024 rows (see below).
    ///
    /// `Projections` still supports a joined construction (the module tests
    /// build one explicitly to prove the decode-width equivalence); `load`
    /// deliberately does not take it.
    ///
    /// The two-part layout is what production's Optimized-Speed pack runs:
    /// Python fuses the shared expert's gate and up into one quantized matmul
    /// of `2 * shared_intermediate` rows (1024 on this pack), and MLX's
    /// affine `quantized_matmul` is width-dependent for row counts 33 to 512:
    /// one 1024-wide call rounds differently from two 512-wide calls there
    /// (and a router joined with them into 1280 rows differs from the
    /// separate 256-row call up to 1024 rows). A port that ran the shared
    /// expert as two 512-row projections (or joined the router into it)
    /// therefore diverged from production on every prompt whose prefill
    /// chunk holds 33 to 512 rows, while matching at <=32 and >=513 rows.
    /// `rust/tools/parity/fused_gateup_prefill_ref.py` records the widths and
    /// row boundaries on this MLX.
    inputs: Projections<QuantizedLinear>,
    /// Whether the router's renorm runs compiled
    /// ([`crate::Fusion::MoeRenorm`]).
    renorm: bool,
    /// The routed gate and up: two projections and a product, or Python's one
    /// fused `[gate | up]` buffer when pairing is on.
    gate_up: GateUp,
    down_proj: ExpertSwitch,
    shared_down_proj: QuantizedLinear,
    shared_expert_gate: QuantizedLinear,
    top_k: i32,
    /// Python's fused launches over the same weights, when the lane is switched on and the block's packing is
    /// one they serve ([`SparseMoe::fused_write`]).
    fused: Option<GroupedMoe>,
}

impl SparseMoe {
    /// Take the weights of the expert block at `module` (`model.layers.N.mlp`),
    /// with the shared expert's gate/up fused under `MTPLX_FUSED_GATE_UP`, and
    /// with the compiled renorm when `renorm` is set.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing or its routed experts do not read
    /// ([`Weights::switch`]), or when `lut4_lm` gate and up projections do
    /// not carry the same input signs, which production's fused path needs
    /// (`_assert_lut4_signs_equal`, `qwen4_exp.py:3174`).
    pub fn load(weights: &mut Weights, module: &str, _join: bool, renorm: bool) -> Result<Self> {
        let top_k = weights.config().text.num_experts_per_tok;
        let router = weights.quantized(&format!("{module}.gate"))?;
        let shared_gate = weights.quantized(&format!("{module}.shared_expert.gate_proj"))?;
        let shared_up = weights.quantized(&format!("{module}.shared_expert.up_proj"))?;
        let gate_proj = weights.switch(&format!("{module}.switch_mlp.gate_proj"))?;
        let up_proj = weights.switch(&format!("{module}.switch_mlp.up_proj"))?;
        same_signs(module, &gate_proj, &up_proj)?;
        // Python's `_fuse_gate_up_sanitize` fuses the shared expert's gate and
        // up (and, for a `lut4_lm` pack, the routed pair) under one switch.
        // The routed pair's format is the pack's lut4 presence for that rule.
        let has_lut4 = matches!(&gate_proj, ExpertSwitch::Lut4(_))
            || matches!(&up_proj, ExpertSwitch::Lut4(_));
        let fuse_gate_up = fused_gate_up_enabled(has_lut4);
        let inputs = if fuse_gate_up {
            vec![router, join_shared_gate_up(module, &shared_gate, &shared_up)?]
        } else {
            vec![router, shared_gate, shared_up]
        };
        // Pairing is attempted only when the switch is on, so an affine pack is
        // never concatenated and then thrown away.
        // `down_proj` is loaded before the gate/up pair is built, because the
        // fused lane reads the down module's own rotation to decide the fold
        // (`_down_proj_h32_spec` takes `module.down_proj`).
        let down_proj = weights.switch(&format!("{module}.switch_mlp.down_proj"))?;
        let paired = fuse_gate_up
            .then(|| ExpertSwitch::pair("switch_mlp", &gate_proj, &up_proj))
            .transpose()?
            .flatten()
            .map(|fused| {
                if fused_out_h32_enabled() {
                    fused.with_down_rotation(&down_proj)
                } else {
                    fused
                }
            });
        let gate_up = paired.map_or_else(
            || GateUp::Apart {
                gate: gate_proj,
                up: up_proj,
            },
            GateUp::Paired,
        );
        let mut block = Self {
            // Never joined: Python's router is its own call, and a joined
            // 1280-row projection rounds differently at prefill rows 33..1024
            // from the router's 256-row call and the shared expert's 1024-row
            // one. `Fusion::MoeJoin` only paid at decode widths on fp16 plus
            // M2; the production M5 bf16 glue already measured it off.
            inputs: Projections::new(inputs, false)?,
            renorm,
            gate_up,
            down_proj,
            shared_down_proj: weights.quantized(&format!("{module}.shared_expert.down_proj"))?,
            shared_expert_gate: weights.quantized(&format!("{module}.shared_expert_gate"))?,
            top_k,
            fused: None,
        };
        if FusedExperts::switched_on() {
            block.fused = block.fuse()?;
        }
        Ok(block)
    }

    /// This block's weights laid out for Python's fused launches, or `None` when its packing or the GPU is not
    /// theirs: the kernels are the Optimized-Speed pack's trunk's and MTP head's, as Python generates them for a
    /// GPU with tensor units.
    fn fuse(&self) -> Result<Option<GroupedMoe>> {
        let gate_up = match &self.gate_up {
            GateUp::Paired(ExpertSwitch::Lut4(stack)) => moe_grouped::GateUp::Lut4(stack),
            GateUp::Apart {
                gate: ExpertSwitch::Affine(gate),
                up: ExpertSwitch::Affine(up),
            } => moe_grouped::GateUp::Affine { gate, up },
            _ => return Ok(None),
        };
        let parts = self.inputs.parts();
        let Some(router) = parts.first() else {
            return Ok(None);
        };
        // `GroupedMoe` joins shared gate and up again, as Python's
        // `moe_grouped_verify.install` does; from the fused projection those
        // halves are row views of its `[gate | up]` pack.
        let (shared_gate, shared_up) = match parts {
            [_, joint] => shared_halves(joint)?,
            [_, gate, up] => (gate.clone(), up.clone()),
            _ => return Ok(None),
        };
        if !tensor_units() || self.top_k != moe_grouped::TOP_K {
            return Ok(None);
        }
        Ok(GroupedMoe::new(&Parts {
            router,
            shared_gate: &shared_gate,
            shared_up: &shared_up,
            shared_down: &self.shared_down_proj,
            shared_expert_gate: &self.shared_expert_gate,
            gate_up,
            down: match &self.down_proj {
                ExpertSwitch::Lut4(stack) => Down::Lut4(stack),
                ExpertSwitch::Affine(stack) => Down::Affine(stack),
            },
        })?)
    }

    /// The arrays [`SparseMoe::fused_write`] reads beside a [`Read`]: none without the lane.
    pub(crate) fn fused_arrays(&self) -> Vec<Array> {
        self.fused.as_ref().map_or_else(Vec::new, |fused| {
            fused.arrays().into_iter().cloned().collect()
        })
    }

    /// The block of `read`'s mixed input written into `read`'s streams, in Python's three or four fused
    /// launches (`moe_grouped_verify.forward`), or `None` when this call keeps the stock block: the lane is
    /// off, the block's packing is not served, or the call has more rows than the launches take.
    ///
    /// The fused launches round differently from the stock block, as Python's do, so the two arms' tokens can
    /// part on a long generation; `rust/tools/parity/README.md` records both.
    ///
    /// # Errors
    ///
    /// Fails when MLX does.
    pub fn fused_write(&self, read: &Read) -> Result<Option<Array>> {
        match &self.fused {
            Some(fused)
                if FusedExperts::enabled()
                    && fused.serves(&read.mixed, &read.streams, &read.inject) =>
            {
                Ok(Some(fused.write(
                    &read.mixed,
                    &read.streams,
                    read.write_weights(),
                )?))
            }
            _ => Ok(None),
        }
    }

    /// `Qwen3NextSparseMoeBlock.__call__` with `norm_topk_prob=True`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_observed(x, &mut |_, _| {})
    }

    /// [`SparseMoe::forward`], handing `observe` the router logits
    /// (`router`), the chosen experts (`inds`), the shared expert's output
    /// (`shared_mlp`) and its gate logit (`shared_gate`), and every expert's
    /// output before weighting (`routed`, `[B, S, k, D]`) where one exists:
    /// a prompt chunk's never does unless [`Fused::Combine`] is off.
    ///
    /// # Errors
    ///
    /// As [`SparseMoe::forward`].
    pub fn forward_observed(
        &self,
        x: &Array,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let mut parts = self.inputs.forward(x)?.into_iter();
        let router_logits = parts
            .next()
            .ok_or_else(|| Error::Config("the expert block has no router".into()))?;
        let (shared_gate_proj, shared_up_proj) = match (parts.next(), parts.next(), parts.next()) {
            (Some(gate_up), None, None) => split_shared_gate_up(&gate_up)?,
            (Some(gate), Some(up), None) => (gate, up),
            _ => {
                return Err(Error::Config(format!(
                    "{} shared expert projections",
                    self.inputs.parts().len()
                )));
            }
        };
        observe("router", &router_logits);
        // G4's census. The stock ops below are counted because no kernel-side counter can see them: the tile and
        // FWHT32 tallies only know about the port's own Metal kernels, so a census built from those alone would
        // report the custom kernels, drop a dozen elementwise steps, and make the grouped lane's reduction look
        // far bigger than it is. Each `stock_step!` wraps one op call and changes no arithmetic.
        let gates = mtplx_mlx::stock_step!("softmax", softmax_axis(router_logits, -1, true)?)?;
        let k = self.top_k;
        let inds = mtplx_mlx::stock_step!(
            "argpartition",
            argpartition_axis(&gates, -k, -1)?.index((.., .., -k..))
        )?;
        observe("inds", &inds);
        let scores = if self.renorm && glue::traced(&gates) {
            glue::router_scores(&gates, &inds)?
        } else {
            let scores =
                mtplx_mlx::stock_step!("take_along_axis", take_along_axis(&gates, &inds, -1)?)?;
            let total = mtplx_mlx::stock_step!("sum", sum_axis(&scores, -1, true)?)?;
            mtplx_mlx::stock_step!("divide", scores.divide(total)?)?
        };
        let product =
            mtplx_mlx::stock_step!("swiglu", swiglu(&shared_gate_proj, &shared_up_proj)?)?;
        let shared = self.shared_down_proj.forward(&product)?;
        observe("shared_mlp", &shared);
        let shared_gate = self.shared_expert_gate.forward(x)?;
        observe("shared_gate", &shared_gate);
        let gating = mtplx_mlx::stock_step!("sigmoid", sigmoid(&shared_gate)?)?;
        let shared = mtplx_mlx::stock_step!("multiply", gating.multiply(&shared)?)?;
        if inds.size() >= SORT_MIN_ROUTES && !RowStable::active() && Fused::Combine.enabled() {
            return self.chunk(x, &inds, &scores, &shared);
        }
        let routed = self.switch_glu(x, &inds)?;
        observe("routed", &routed);
        let weighted =
            mtplx_mlx::stock_step!("multiply", routed.multiply(scores.expand_dims(-1)?)?)?;
        let routed = mtplx_mlx::stock_step!("sum", sum_axis(weighted, -2, false)?)?;
        Ok(mtplx_mlx::stock_step!("add", routed.add(&shared)?)?)
    }

    /// The routed experts `inds` of a prompt chunk's rows `x`, weighted by `scores` and joined with the gated
    /// `shared` expert: [`SparseMoe::switch_glu`]'s sorted arm and the sum after it, without the copies. The token
    /// rows are rotated once and read through the sort's row map, where the sorted arm gathers and rotates a copy
    /// for each expert, and [`Chunk::combine`] reads the outputs where they are. The same bits.
    fn chunk(&self, x: &Array, inds: &Array, scores: &Array, shared: &Array) -> Result<Array> {
        let width = x.shape()[x.ndim() - 1];
        let plan = RoutePlan::of_chunk(inds)?;
        let map = plan.token_rows(self.top_k)?;
        let tokens = x.reshape(&[-1, 1, width])?;
        let (gated, folded) = match &self.gate_up {
            GateUp::Paired(ExpertSwitch::Lut4(stack)) if stack.tiles(x.dtype())? => {
                stack.forward_sorted(&tokens, Some(&map), &plan, false)?
            }
            gate_up => {
                let rows = mtplx_mlx::stock_step!("take_axis", take_axis(&tokens, &map, 0)?)?;
                gate_up.forward(&rows, plan.sorted_idx(), true)?
            }
        };
        let sorted = match &self.down_proj {
            ExpertSwitch::Lut4(stack) if stack.tiles(gated.dtype())? => {
                stack.forward_sorted(&gated, None, &plan, folded)?.0
            }
            down if folded => down.forward_pre_rotated(&gated, plan.sorted_idx(), true)?,
            down => down.forward(&gated, plan.sorted_idx(), true)?,
        };
        let joined = Chunk {
            sorted: &sorted.reshape(&[-1, width])?,
            inv_order: plan.inv_order(),
            scores: &scores.reshape(&[-1, self.top_k])?,
            shared: &shared.reshape(&[-1, width])?,
        }
        .combine()?;
        Ok(joined.reshape(x.shape())?)
    }

    /// `SwitchGLU.__call__(x, indices)`: `[B, S, D]` and `[B, S, k]` to `[B, S, k, D]`.
    ///
    /// Under [`RowStable`] it keeps the unsorted call at any width: that
    /// computes every (row, expert) pair on its own, as a one-row decode does,
    /// where the expert-sorted call (from 64 routes, the block drafter's 8-row
    /// verify) multiplies the rows of an expert together.
    pub(crate) fn switch_glu(&self, x: &Array, indices: &Array) -> Result<Array> {
        let x = mtplx_mlx::stock_step!("expand_dims", x.expand_dims(-2)?.expand_dims(-3)?)?;
        let routes = indices.size();
        if routes < SORT_MIN_ROUTES || RowStable::active() {
            // Both projections sort the *same* router indices. Gate/up derives the ordering for its
            // launch and hands it back; down reuses it rather than flattening and argsorting again --
            // four device nodes per block per token, across all 40 layers of a decode step. The
            // hand-off is by value, not by key: the arrays down uses are the ones gate/up built.
            let (gated, folded, plan) = self.gate_up.forward_planned(&x, indices, false)?;
            let (out, _, _) =
                self.down_proj
                    .forward_with_plan(&gated, indices, false, folded, plan.as_ref())?;
            return Ok(mtplx_mlx::stock_step!("squeeze", out.squeeze_axes(&[-2])?)?);
        }
        // `_gather_sort`: rows ordered by expert, then `_scatter_unsort`.
        let shape = indices.shape().to_vec();
        let per_row = *shape
            .last()
            .ok_or_else(|| Error::Config("router indices without axes".into()))?;
        let flat = mtplx_mlx::stock_step!("flatten", indices.flatten(None, None)?)?;
        let order = mtplx_mlx::stock_step!("argsort", argsort_axis(&flat, 0)?)?;
        let inv_order = mtplx_mlx::stock_step!("argsort", argsort_axis(&order, 0)?)?;
        let width = x.shape()[x.ndim() - 1];
        let rows = mtplx_mlx::stock_step!("reshape", x.reshape(&[-1, 1, width])?)?;
        let per_row = Array::from_int(per_row).as_dtype(order.dtype())?;
        let sorted_x = mtplx_mlx::stock_step!(
            "take_axis",
            take_axis(&rows, order.floor_divide(&per_row)?, 0)?
        )?;
        let sorted_idx = mtplx_mlx::stock_step!("take_axis", take_axis(&flat, &order, 0)?)?;
        let (gated, folded) = self.gate_up.forward(&sorted_x, &sorted_idx, true)?;
        let out = if folded {
            self.down_proj
                .forward_pre_rotated(&gated, &sorted_idx, true)?
        } else {
            self.down_proj.forward(&gated, &sorted_idx, true)?
        };
        let out = mtplx_mlx::stock_step!("take_axis", take_axis(&out, &inv_order, 0)?)?;
        let mut unflat = shape;
        unflat.extend_from_slice(&out.shape()[1..]);
        Ok(mtplx_mlx::stock_step!(
            "reshape",
            out.reshape(&unflat)?.squeeze_axes(&[-2])?
        )?)
    }
}

/// `MTPLX_PREFILL_MOE_FUSED_OUT_H32`, the fold of `down_proj`'s block-32 input
/// rotation into the paired gate/up epilogue.
///
/// **Off by default here** even though Python's `fused_out_h32_enabled` is on
/// unless the value is explicitly falsy, for two reasons that are now measured
/// rather than assumed. First, the port's fused arm does not yet reproduce
/// Python's fused tokens (`rust/tools/parity/README.md`). Second, and on its own
/// sufficient: served AR on the Speed pack shows the fold **costs** 0.4-0.8 ms a
/// token on top of pairing (2026-12-20, `rust/tools/parity/results/port-flags-*`),
/// so mirroring Python's default here would trade speed for a numerics claim the
/// port has not earned. Setting the variable to `1` selects it.
fn fused_out_h32_enabled() -> bool {
    gate_up_switch(
        std::env::var("MTPLX_PREFILL_MOE_FUSED_OUT_H32")
            .ok()
            .as_deref(),
    )
}

/// `MTPLX_FUSED_GATE_UP`, read the way Python actually decides to fuse.
///
/// Python's `_fused_gate_up_enabled` (`qwen4_exp.py:4278`) defaults to off, but
/// that is only half of what Python consults: `_fuse_gate_up_sanitize`
/// (`qwen4_exp.py:5494-5501`) proceeds when that returns true **or** when the pack
/// carries `lut4_lm` keys and the variable does not explicitly say off. Every
/// `lut4_lm` pack is therefore fused by default, and the Optimized-Speed pack's own
/// startup line says so: `sanitize fused gate+up: 80 modules`. For a pure affine
/// pack the switch alone decides, exactly as Python's affine branch does.
///
/// The switch fuses both the routed gate/up pair and the shared expert's
/// gate/up. Routing is where the two halves differ numerically: the routed
/// `lut4_lm` pairing is bit-inert (the tile kernel's epilogue rounds each
/// accumulator to the activation dtype before the product), while the affine
/// shared expert's fusion changes the quantized matmul's output width from
/// two 512-row calls to one 1024-row call. MLX's affine `quantized_matmul`
/// rounds differently across widths for 33 to 512 rows, so production's fused
/// shared expert differs from the unfused arm there (see [`SparseMoe`] and
/// `rust/tools/parity/fused_gateup_prefill_ref.py`). The port must run the
/// same fused width production does, not merely keep its pairing bit-inert.
///
/// `has_lut4` is whether the pack carries `lut4_lm` weights (its routed gate/up
/// are one on the Optimized-Speed pack, while the Quality pack's are affine).
fn fused_gate_up_enabled(has_lut4: bool) -> bool {
    fused_gate_up_from(std::env::var("MTPLX_FUSED_GATE_UP").ok().as_deref(), has_lut4)
}

/// [`fused_gate_up_enabled`] for an explicit switch value and pack kind, for
/// tests and diagnostics.
fn fused_gate_up_from(raw: Option<&str>, has_lut4: bool) -> bool {
    gate_up_switch(raw) || (has_lut4 && pairs_unless_explicitly_off(raw))
}

/// Join the shared expert's gate and up projections along their output rows,
/// Python's `_FusedGateUpMLP` (`gu_w = concatenate([gate, up], axis=0)`).
fn join_shared_gate_up(
    module: &str,
    gate: &QuantizedLinear,
    up: &QuantizedLinear,
) -> Result<QuantizedLinear> {
    let same = |a: &Array, b: &Array| {
        a.dtype() == b.dtype() && a.ndim() == 2 && a.shape()[1..] == b.shape()[1..]
    };
    if gate.bits != up.bits
        || gate.group_size != up.group_size
        || !same(&gate.weight, &up.weight)
        || !same(&gate.scales, &up.scales)
        || !same(&gate.biases, &up.biases)
    {
        return Err(Error::Config(format!(
            "{module}: shared_expert gate/up cannot be fused"
        )));
    }
    let join = |pick: fn(&QuantizedLinear) -> &Array| -> Result<Array> {
        Ok(concatenate(&[pick(gate), pick(up)], 0)?)
    };
    Ok(QuantizedLinear {
        weight: join(|p| &p.weight)?,
        scales: join(|p| &p.scales)?,
        biases: join(|p| &p.biases)?,
        group_size: gate.group_size,
        bits: gate.bits,
    })
}

/// Split a fused `[gate | up]` shared projection's output into its halves.
fn split_shared_gate_up(gate_up: &Array) -> Result<(Array, Array)> {
    let halves = split_equal(gate_up, 2, -1)?;
    let [gate, up] = <[Array; 2]>::try_from(halves)
        .map_err(|parts| Error::Config(format!("{} shared expert halves", parts.len())))?;
    Ok((gate, up))
}

/// The two row views of a fused shared expert projection, for the grouped
/// expert lane's own packing.
fn shared_halves(joined: &QuantizedLinear) -> Result<(QuantizedLinear, QuantizedLinear)> {
    let rows = joined.out_features();
    if rows <= 0 || rows % 2 != 0 {
        return Err(Error::Config(format!(
            "a fused shared expert projection of {rows} rows"
        )));
    }
    let half = rows / 2;
    let view = |start: i32, stop: i32| QuantizedLinear {
        weight: joined.weight.index(start..stop),
        scales: joined.scales.index(start..stop),
        biases: joined.biases.index(start..stop),
        group_size: joined.group_size,
        bits: joined.bits,
    };
    Ok((view(0, half), view(half, rows)))
}

/// Python's `lut4_lm` reading of one value: on unless the string is explicitly
/// falsy. Unset, empty and unrecognised values all select pairing, because
/// `_fuse_gate_up_sanitize` only stops for `0`, `false`, `no` or `off`.
fn pairs_unless_explicitly_off(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_lowercase).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// The switch's reading of one value, split out so the spellings are testable
/// without mutating this process's environment.
fn gate_up_switch(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        matches!(
            value.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// When `gate` and `up` are both `lut4_lm`, their input signs are
/// byte-identical: both absent, or both present and equal
/// (`_assert_lut4_signs_equal`). Python checks this only on its fused
/// gate-and-up path; the port checks it at load, as both Qwen4-35B-A3B packs
/// pass it. Projections of different formats run apart, as Python's unfused
/// stock arm runs them, and have nothing to share.
fn same_signs(module: &str, gate: &ExpertSwitch, up: &ExpertSwitch) -> Result<()> {
    let same = match (gate, up) {
        (ExpertSwitch::Lut4(_), ExpertSwitch::Lut4(_)) => match (gate.signs(), up.signs()) {
            (None, None) => true,
            (Some(a), Some(b)) => a.eq_exact(b)?,
            _ => false,
        },
        _ => true,
    };
    if same {
        Ok(())
    } else {
        Err(Error::Config(format!(
            "{module}: gate_proj and up_proj carry different hadamard_in_signs"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::SparseMoe;
    use crate::Result;
    use crate::glue::Projections;
    use crate::glue::tests::{HIDDEN, each_call, quantized, same_bits, switch};
    use crate::qsa::tests::bf16_normal;

    /// An expert block with the Quality pack's router (256 experts, top 8)
    /// and shared expert (512 wide), random weights; its routed experts are
    /// 64 wide instead of 512, which no fusion touches. The same weights for
    /// any `join` and `renorm`.
    fn quality(join: bool, renorm: bool) -> Result<SparseMoe> {
        let inputs = [256, 512, 512]
            .into_iter()
            .zip(700u64..)
            .map(|(width, seed)| quantized(width, HIDDEN, seed))
            .collect::<Result<Vec<_>>>()?;
        Ok(SparseMoe {
            inputs: Projections::new(inputs, join)?,
            renorm,
            gate_up: super::GateUp::Apart {
                gate: super::ExpertSwitch::Affine(switch(256, 64, HIDDEN, 703)?),
                up: super::ExpertSwitch::Affine(switch(256, 64, HIDDEN, 704)?),
            },
            down_proj: super::ExpertSwitch::Affine(switch(256, HIDDEN, 64, 705)?),
            shared_down_proj: quantized(HIDDEN, 512, 706)?,
            shared_expert_gate: quantized(1, HIDDEN, 707)?,
            top_k: 8,
            fused: None,
        })
    }

    /// `glued` gives `stock`'s output bit for bit, and routes to the same
    /// experts, at every decode call shape, plain and row-stable.
    fn same_as_stock(stock: &SparseMoe, glued: &SparseMoe) -> Result<()> {
        each_call(|batch, rows, seed| {
            let x = bf16_normal(&[batch, rows, HIDDEN], seed)?;
            let mut want_inds = None;
            let want = stock.forward_observed(&x, &mut |name, array| {
                if name == "inds" {
                    want_inds = Some(array.clone());
                }
            })?;
            let mut got_inds = None;
            let got = glued.forward_observed(&x, &mut |name, array| {
                if name == "inds" {
                    got_inds = Some(array.clone());
                }
            })?;
            let (Some(want_inds), Some(got_inds)) = (want_inds, got_inds) else {
                panic!("no router choice observed");
            };
            assert!(same_bits(&got_inds, &want_inds)?, "experts {batch}x{rows}");
            assert!(
                same_bits(&got, &want)?,
                "{batch}x{rows}, row-stable {}",
                mtplx_mlx::RowStable::active()
            );
            Ok(())
        })
    }

    /// A pack whose gate and up are not one paired lut4 module has no fused launches, whatever the switch says.
    #[test]
    fn an_affine_pack_keeps_the_stock_block() -> Result<()> {
        for join in [false, true] {
            assert!(quality(join, join)?.fuse()?.is_none(), "joined {join}");
        }
        Ok(())
    }

    /// The glued block (router and shared inputs joined, the renorm
    /// compiled) gives the stock block's output bit for bit, and routes to
    /// the same experts.
    #[test]
    fn glued_block_equals_the_stock_block() -> Result<()> {
        let glued = quality(true, true)?;
        assert!(glued.inputs.is_joined() && glued.renorm);
        same_as_stock(&quality(false, false)?, &glued)
    }

    /// The join alone (router and shared inputs joined, the stock renorm)
    /// gives the stock block's output bit for bit.
    #[test]
    fn joined_inputs_alone_equal_the_stock_block() -> Result<()> {
        let joined = quality(true, false)?;
        assert!(joined.inputs.is_joined() && !joined.renorm);
        same_as_stock(&quality(false, false)?, &joined)
    }

    /// The compiled renorm alone (each input its own projection) gives the
    /// stock block's output bit for bit.
    #[test]
    fn compiled_renorm_alone_equals_the_stock_block() -> Result<()> {
        let compiled = quality(false, true)?;
        assert!(!compiled.inputs.is_joined() && compiled.renorm);
        same_as_stock(&quality(false, false)?, &compiled)
    }

    /// A `lut4_lm` projection of 4 experts, 8 rows and 64 inputs, rotated
    /// with the signs `flip` gives (+1, except -1 where `flip(i)`), or
    /// without signs when `flip` is `None`.
    fn lut4(flip: Option<fn(i32) -> bool>) -> Result<super::ExpertSwitch> {
        use mtplx_mlx::Lut4Switch;
        use mtplx_mlx::mlx_rs::ops::zeros_dtype;
        use mtplx_mlx::mlx_rs::{Array, Dtype};
        let signs = flip.map(|flip| {
            let values: Vec<i8> = (0..64).map(|i| if flip(i) { -1 } else { 1 }).collect();
            Array::from_slice(&values, &[64])
        });
        Ok(super::ExpertSwitch::Lut4(Lut4Switch::new(
            "test",
            zeros_dtype(&[4, 8, 8], Dtype::Uint32)?,
            zeros_dtype(&[4, 8, 2], Dtype::Float16)?,
            signs,
            Some(32),
            32,
        )?))
    }

    /// `lut4_lm` gate and up with the same signs pass, and with different
    /// signs, or signs on one only, are refused; one affine and one
    /// `lut4_lm` pass.
    #[test]
    fn gate_and_up_must_share_their_signs() -> Result<()> {
        let even: fn(i32) -> bool = |i| i % 2 == 0;
        super::same_signs("m", &lut4(Some(even))?, &lut4(Some(even))?)?;
        super::same_signs("m", &lut4(None)?, &lut4(None)?)?;
        for (gate, up) in [
            (lut4(Some(even))?, lut4(Some(|i| i % 3 == 0))?),
            (lut4(Some(even))?, lut4(None)?),
        ] {
            let refused = super::same_signs("m", &gate, &up);
            assert!(
                matches!(&refused, Err(crate::Error::Config(m)) if m.contains("different hadamard_in_signs")),
                "{refused:?}"
            );
        }
        let affine = super::ExpertSwitch::Affine(switch(4, 8, 64, 711)?);
        super::same_signs("m", &affine, &lut4(Some(even))?)?;
        Ok(())
    }

    /// Random `±1` signs of `width`, as `int8`.
    fn random_signs(width: i32, seed: u64) -> Result<mtplx_mlx::mlx_rs::Array> {
        use mtplx_mlx::mlx_rs::{Array, Dtype, random};
        Ok(
            random::randint::<_, i32>(0, 2, &[width], &random::key(seed)?)?
                .multiply(Array::from_int(2))?
                .subtract(Array::from_int(1))?
                .as_dtype(Dtype::Int8)?,
        )
    }

    /// `lut4_lm` experts, 256 of them, `outputs` by `inputs` in groups of 32
    /// rotated with `signs`, with random codes and scales.
    fn lut4_experts(
        outputs: i32,
        inputs: i32,
        signs: mtplx_mlx::mlx_rs::Array,
        seed: u64,
    ) -> Result<super::ExpertSwitch> {
        use mtplx_mlx::Lut4Switch;
        use mtplx_mlx::mlx_rs::{Array, Dtype, random};
        let key = |offset: u64| random::key(seed + offset);
        let nibbles = random::randint::<_, u32>(0, 16, &[256, outputs, inputs / 8, 8], &key(0)?)?;
        let shifts = Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8]);
        let codes = nibbles.left_shift(&shifts)?.sum_axis(-1, false)?;
        let scales =
            random::uniform::<_, f32>(0.01_f32, 0.04_f32, &[256, outputs, inputs / 32], &key(1)?)?
                .as_dtype(Dtype::Float16)?;
        Ok(super::ExpertSwitch::Lut4(Lut4Switch::new(
            "test",
            codes,
            scales,
            Some(signs),
            Some(32),
            32,
        )?))
    }

    /// An expert block on `lut4_lm` experts, on the kernels: the
    /// expert-sorted call of 64 routes (an 8-row verify) gives the bits of
    /// the unsorted call that row-stable mode keeps, so sorting the routes
    /// moves no token's output.
    #[test]
    fn a_lut4_blocks_sorted_call_equals_its_row_stable_call() -> Result<()> {
        use mtplx_mlx::RowStable;
        use mtplx_mlx::mlx_rs::{Dtype, random};
        if !mtplx_mlx::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        let shared = random_signs(HIDDEN, 810)?;
        let mut block = quality(false, false)?;
        block.gate_up = super::GateUp::Apart {
            gate: lut4_experts(64, HIDDEN, shared.clone(), 811)?,
            up: lut4_experts(64, HIDDEN, shared, 812)?,
        };
        block.down_proj = lut4_experts(HIDDEN, 64, random_signs(64, 813)?, 814)?;
        let x = bf16_normal(&[1, 8, HIDDEN], 815)?;
        let indices = random::randint::<_, i32>(0, 64, &[1, 8, 8], &random::key(816)?)?
            .as_dtype(Dtype::Uint32)?;
        let sorted = block.switch_glu(&x, &indices)?;
        let stable = {
            let _row_stable = RowStable::enter();
            block.switch_glu(&x, &indices)?
        };
        assert_eq!(sorted.shape(), [1, 8, 8, HIDDEN]);
        assert_eq!(sorted.dtype(), Dtype::Bfloat16);
        assert!(same_bits(&sorted, &stable)?);
        Ok(())
    }

    /// A chunk's path (rows read through the sort's map, outputs combined in one launch) gives the block's bits
    /// for every packing of the experts, from the narrowest sorted call to a prompt chunk and for two streams.
    #[test]
    fn a_chunk_without_copies_equals_the_block() -> Result<()> {
        use crate::fused::Fused;
        use mtplx_mlx::launches;
        let shared = random_signs(HIDDEN, 830)?;
        let pair = super::ExpertSwitch::pair(
            "switch_mlp",
            &lut4_experts(64, HIDDEN, shared.clone(), 831)?,
            &lut4_experts(64, HIDDEN, shared, 832)?,
        )?
        .ok_or_else(|| crate::Error::Config("two lut4 halves were expected to pair".into()))?;
        let down = || lut4_experts(HIDDEN, 64, random_signs(64, 833)?, 834);
        let mut blocks = vec![("affine", quality(true, true)?)];
        for (name, gate_up, lut4_down) in [
            ("lut4 pair, affine down", pair.clone(), false),
            ("lut4 pair, lut4 down", pair.clone(), true),
            ("folded lut4 pair", pair.with_down_rotation(&down()?), true),
        ] {
            let mut block = quality(true, true)?;
            block.gate_up = super::GateUp::Paired(gate_up);
            if lut4_down {
                block.down_proj = down()?;
            }
            blocks.push((name, block));
        }
        for (name, block) in blocks {
            if name != "affine" && !mtplx_mlx::tensor_units() {
                eprintln!("skipped: this GPU has no tensor units");
                continue;
            }
            for (batch, rows) in [(1, 7), (1, 8), (2, 40), (1, 600), (1, 2048)] {
                let x = bf16_normal(&[batch, rows, HIDDEN], 835)?;
                let run = |combined: bool| -> Result<(mtplx_mlx::mlx_rs::Array, u32)> {
                    let _arm = Fused::Combine.force(combined);
                    let _ = launches::take();
                    let out = block.forward(&x)?;
                    Ok((out, launches::take().matching("moe_combine").min(1)))
                };
                let ((want, none), (got, count)) = (run(false)?, run(true)?);
                let label = format!("{name}, {batch}x{rows}");
                assert_eq!((none, count), (0, u32::from(batch * rows >= 8)), "{label}");
                assert!(same_bits(&got, &want)?, "{label}");
            }
        }
        Ok(())
    }

    /// A `lut4_lm` forward runs: these 8 outputs are no multiple of 64, so
    /// the float32 reference serves, as in Python, in `gather_qmm`'s shape.
    #[test]
    fn a_lut4_forward_runs_on_the_reference_when_the_kernels_do_not_fit() -> Result<()> {
        use mtplx_mlx::mlx_rs::Dtype;
        use mtplx_mlx::mlx_rs::ops::zeros_dtype;
        let x = zeros_dtype(&[1, 1, 1, 1, 64], Dtype::Bfloat16)?;
        let indices = zeros_dtype(&[1, 1, 8], Dtype::Uint32)?;
        let out = lut4(Some(|i| i % 2 == 0))?.forward(&x, &indices, false)?;
        assert_eq!(out.shape(), [1, 1, 8, 1, 8]);
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        Ok(())
    }

    /// Pairing two `lut4_lm` halves gives Python's fused buffer: both halves' rows
    /// in one module, and one launch writing the product. An affine half returns
    /// `None`, which is why an affine pack runs the two projections apart.
    #[test]
    fn pairing_two_lut4_halves_fuses_their_rows() -> Result<()> {
        let shared = random_signs(HIDDEN, 820)?;
        let gate = lut4_experts(64, HIDDEN, shared.clone(), 821)?;
        let up = lut4_experts(64, HIDDEN, shared, 822)?;
        let pair = super::ExpertSwitch::pair("switch_mlp", &gate, &up)?
            .ok_or_else(|| crate::Error::Config("two lut4 halves were expected to pair".into()))?;
        let super::ExpertSwitch::Lut4(fused) = &pair else {
            return Err(crate::Error::Config(
                "a paired switch is not lut4_lm".into(),
            ));
        };
        assert!(fused.paired);
        assert_eq!(fused.output_dims(), 128, "both halves' rows");
        assert_eq!(fused.output_cols(), 64, "one column is one gate/up pair");
        assert_eq!(fused.up_offset(), 64, "the up half follows the gate rows");
        Ok(())
    }

    /// The switch accepts exactly Python's spellings and nothing else, so an
    /// unset or empty variable keeps the stock arm.
    #[test]
    fn the_fused_switch_reads_pythons_spellings() {
        for on in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(super::gate_up_switch(Some(on)), "{on:?} must pair");
        }
        for off in [
            None,
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
            Some(""),
        ] {
            assert!(!super::gate_up_switch(off), "{off:?} must not pair");
        }
    }

    /// The `lut4_lm` reading pairs on everything except the four explicit off
    /// spellings, and the place it differs from [`super::gate_up_switch`] is
    /// exactly where Python's two clauses differ: an unset or empty variable, and
    /// anything that is not a recognised spelling at all.
    #[test]
    fn a_lut4_pack_pairs_unless_the_value_says_off() {
        for on in [None, Some(""), Some("1"), Some("TRUE"), Some(" on ")] {
            assert!(super::pairs_unless_explicitly_off(on), "{on:?} must pair");
        }
        for off in [Some("0"), Some("FALSE"), Some(" no "), Some("Off")] {
            assert!(
                !super::pairs_unless_explicitly_off(off),
                "{off:?} must not pair"
            );
        }
        // An unrecognised value is not a refusal, so it pairs -- and that is the
        // only case where a typo in the environment silently keeps the fast lane.
        assert!(
            super::pairs_unless_explicitly_off(Some("maybe")),
            "an unread value must not read as an explicit off"
        );
        // The two readings must disagree on exactly the values Python's second
        // clause rescues, and agree everywhere else.
        let differs = [None, Some(""), Some("maybe")]
            .into_iter()
            .filter(|&v| super::pairs_unless_explicitly_off(v) != super::gate_up_switch(v))
            .count();
        assert_eq!(
            differs, 3,
            "the readings differ only where lut4 pairs by default"
        );
        for same in [Some("1"), Some("true"), Some("0"), Some("off"), Some("no")] {
            assert_eq!(
                super::pairs_unless_explicitly_off(same),
                super::gate_up_switch(same),
                "{same:?} must read the same either way"
            );
        }
    }

    /// The Optimized-Speed pack's shared expert as Python's `_FusedGateUpMLP`
    /// builds it (`fused`: one 1024-row gate/up projection) or as its unfused
    /// arm does (two 512-row projections), with the router separate in both.
    fn quality_shared(fused: bool) -> Result<SparseMoe> {
        let router = quantized(256, HIDDEN, 700)?;
        let gate = quantized(512, HIDDEN, 701)?;
        let up = quantized(512, HIDDEN, 702)?;
        let inputs = if fused {
            vec![
                router,
                super::join_shared_gate_up("shared_expert", &gate, &up)?,
            ]
        } else {
            vec![router, gate, up]
        };
        Ok(SparseMoe {
            inputs: Projections::new(inputs, false)?,
            renorm: false,
            gate_up: super::GateUp::Apart {
                gate: super::ExpertSwitch::Affine(switch(256, 64, HIDDEN, 703)?),
                up: super::ExpertSwitch::Affine(switch(256, 64, HIDDEN, 704)?),
            },
            down_proj: super::ExpertSwitch::Affine(switch(256, HIDDEN, 64, 705)?),
            shared_down_proj: quantized(HIDDEN, 512, 706)?,
            shared_expert_gate: quantized(1, HIDDEN, 707)?,
            top_k: 8,
            fused: None,
        })
    }

    /// Production's fused shared expert is one 1024-row quantized matmul (the
    /// router stays its own 256-row projection). Its block output moves away
    /// from the unfused arm exactly where MLX's affine `quantized_matmul`
    /// moves with width: 32 rows unchanged, 33 to 512 changed, 513 and up
    /// unchanged again. This is the `MTPLX_FUSED_GATE_UP=1` prefill difference
    /// the README recorded as "unchanged at 32, changed at 33"; the port used
    /// to run the unfused layout and so diverged on the autumn prompt's 34/35
    /// prefill rows while matching on the 30-row ocean prompt.
    #[test]
    fn fused_shared_gate_up_matches_pythons_width_boundaries() -> Result<()> {
        let separate = quality_shared(false)?;
        let fused = quality_shared(true)?;
        assert_eq!(fused.inputs.parts().len(), 2);
        assert_eq!(fused.inputs.parts()[0].out_features(), 256, "router");
        assert_eq!(fused.inputs.parts()[1].out_features(), 1024, "gate | up");
        for (rows, same) in [
            (32_i32, true),
            (33, false),
            (35, false),
            (64, false),
            (256, false),
            (512, false),
            (513, true),
            (1024, true),
        ] {
            let x = bf16_normal(&[1, rows, HIDDEN], 900 + rows as u64)?;
            let want = separate.forward(&x)?;
            let got = fused.forward(&x)?;
            assert_eq!(same_bits(&got, &want)?, same, "{rows} rows");
        }
        Ok(())
    }

    /// The shared expert follows Python's two clauses: a `lut4_lm` pack fuses
    /// by default, an affine pack only when the environment asks.
    #[test]
    fn the_fused_switch_reads_the_pack_kind() {
        for (raw, has_lut4, want) in [
            (None, true, true),
            (None, false, false),
            (Some("0"), true, false),
            (Some("0"), false, false),
            (Some("1"), true, true),
            (Some("1"), false, true),
            (Some("maybe"), true, true),
            (Some("maybe"), false, false),
        ] {
            assert_eq!(
                super::fused_gate_up_from(raw, has_lut4),
                want,
                "{raw:?} {has_lut4}"
            );
        }
    }

    /// The shared-expert projections against `rust/tools/parity/fused-gateup-prefill-ref.json`:
    /// Python's deterministic packed weights and inputs, with the digests of
    /// every layout's quantized matmul. The port's production layout is the
    /// 1024-row fused gate/up (plus its separate 256-row router), and its
    /// output digest must equal Python's production `_FusedGateUpMLP` call at
    /// every row count, including the 33..512 band where the 1024- and
    /// 512-row calls diverge.
    #[test]
    fn fused_shared_gate_up_matches_productions_prefill_fixture() -> Result<()> {
        use mtplx_mlx::QuantizedLinear;
        use mtplx_mlx::mlx_rs::ops::concatenate;
        use mtplx_mlx::mlx_rs::{Array, Dtype};
        use serde_json::Value;
        use sha2::{Digest, Sha256};
        use std::fmt::Write as _;

        fn packed(out: i32, inputs: i32) -> Result<Array> {
            let mut words = Vec::with_capacity((out * inputs / 4) as usize);
            for r in 0..out as u32 {
                for c in 0..(inputs / 4) as u32 {
                    let b0 = (r * 37 + c * 11 + 3) % 256;
                    let b1 = (r * 17 + c * 29 + 5) % 256;
                    let b2 = (r * 7 + c * 43 + 9) % 256;
                    let b3 = (r * 53 + c * 3 + 13) % 256;
                    words.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
            }
            Ok(Array::from_slice(&words, &[out, inputs / 4]))
        }
        fn scales(out: i32, inputs: i32) -> Result<Array> {
            let groups = inputs / 64;
            let mut values = Vec::with_capacity((out * groups) as usize);
            for r in 0..out as u32 {
                for g in 0..groups as u32 {
                    values.push((1 + ((r * 5 + g * 3 + 1) % 7)) as f32 / 128.0);
                }
            }
            Ok(Array::from_slice(&values, &[out, groups]).as_dtype(Dtype::Bfloat16)?)
        }
        fn biases(out: i32, inputs: i32) -> Result<Array> {
            let groups = inputs / 64;
            let mut values = Vec::with_capacity((out * groups) as usize);
            for r in 0..out as u32 {
                for g in 0..groups as u32 {
                    values.push((((r * 3 + g * 7 + 2) % 8) as f32 - 4.0) / 256.0);
                }
            }
            Ok(Array::from_slice(&values, &[out, groups]).as_dtype(Dtype::Bfloat16)?)
        }
        fn activation(rows: i32) -> Result<Array> {
            let mut values = Vec::with_capacity((rows * HIDDEN) as usize);
            for r in 0..rows as u32 {
                for c in 0..HIDDEN as u32 {
                    values.push((((r * 13 + c * 7) % 17) as f32 - 8.0) / 64.0);
                }
            }
            Ok(Array::from_slice(&values, &[rows, HIDDEN]).as_dtype(Dtype::Bfloat16)?)
        }
        fn digest(array: &Array) -> Result<String> {
            let bits = array.view_dtype(Dtype::Uint16)?.contiguous()?;
            bits.eval()?;
            let mut hash = Sha256::new();
            for word in bits.as_slice::<u16>() {
                hash.update(word.to_le_bytes());
            }
            Ok(hash.finalize().iter().fold(String::new(), |mut hex, byte| {
                write!(hex, "{byte:02x}").expect("a string takes text");
                hex
            }))
        }
        let linear = |out: i32, inputs: i32| -> Result<QuantizedLinear> {
            Ok(QuantizedLinear {
                weight: packed(out, inputs)?,
                scales: scales(out, inputs)?,
                biases: biases(out, inputs)?,
                group_size: 64,
                bits: 8,
            })
        };
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/parity/fused-gateup-prefill-ref.json");
        let text = std::fs::read_to_string(&path).map_err(|error| {
            crate::Error::Config(format!("{}: {error}", path.display()))
        })?;
        let doc: Value = serde_json::from_str(&text).map_err(|error| {
            crate::Error::Config(format!("fused-gateup-prefill-ref.json: {error}"))
        })?;
        let router = linear(256, HIDDEN)?;
        let gate = linear(512, HIDDEN)?;
        let up = linear(512, HIDDEN)?;
        let fused = super::join_shared_gate_up("shared_expert", &gate, &up)?;
        let joined = QuantizedLinear {
            weight: concatenate(&[&router.weight, &gate.weight, &up.weight], 0)?,
            scales: concatenate(&[&router.scales, &gate.scales, &up.scales], 0)?,
            biases: concatenate(&[&router.biases, &gate.biases, &up.biases], 0)?,
            group_size: 64,
            bits: 8,
        };
        let rows = doc["rows"].as_object().ok_or_else(|| {
            crate::Error::Config("fused-gateup-prefill-ref.json has no rows".into())
        })?;
        let mut compared = 0;
        for (name, entry) in rows {
            let count: i32 = name.parse().map_err(|_| {
                crate::Error::Config(format!("fused-gateup-prefill-ref.json row {name}"))
            })?;
            let x = activation(count)?;
            let qmm = &entry["digest"]["qmm"];
            let check = |name: &str, array: &Array| -> Result<()> {
                let want = qmm[name].as_str().ok_or_else(|| {
                    crate::Error::Config(format!("fixture lacks qmm digest {name}"))
                })?;
                assert_eq!(digest(array)?, want, "{name} at {count} rows");
                Ok(())
            };
            check("router_256", &router.forward(&x)?)?;
            check("separate_gate_512", &gate.forward(&x)?)?;
            check("separate_up_512", &up.forward(&x)?)?;
            let fused_out = fused.forward(&x)?;
            check("fused_gu_1024", &fused_out)?;
            check("joined_1280", &joined.forward(&x)?)?;
            // Python's production fused shared-expert call (DQ-GEMM from 512
            // rows) has the same digest as the port's qmm at this width.
            let production = entry["digest"]["production"]["fused_gu_1024"]
                .as_str()
                .ok_or_else(|| crate::Error::Config("fixture lacks production digest".into()))?;
            assert_eq!(
                digest(&fused_out)?,
                production,
                "production fused shared expert at {count} rows"
            );
            compared += 1;
        }
        assert!(compared >= 10, "fixture rows compared: {compared}");
        Ok(())
    }
}
