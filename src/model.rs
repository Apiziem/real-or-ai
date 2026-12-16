//! ViT-Base/16 inference matching the pinned CapCheck classifier.
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, ops};
use image::RgbImage;
use std::path::Path;

const WIDTH: usize = 768;
const PATCH: usize = 16;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const TOKENS: usize = 197;
const EPS: f64 = 1e-12;

pub const MODEL_ID: &str = "aaronkantrowitz/ai-image-detection";
pub const REVISION: &str = "a6661e07d38f1a097bba07ca9415538819278f09";

struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
}

impl Block {
    fn new(vb: VarBuilder<'_>) -> candle_core::Result<Self> {
        let attn = vb.pp("attention.attention");
        Ok(Self {
            norm1: layer_norm(WIDTH, EPS, vb.pp("layernorm_before"))?,
            norm2: layer_norm(WIDTH, EPS, vb.pp("layernorm_after"))?,
            q: linear(WIDTH, WIDTH, attn.pp("query"))?,
            k: linear(WIDTH, WIDTH, attn.pp("key"))?,
            v: linear(WIDTH, WIDTH, attn.pp("value"))?,
            out: linear(WIDTH, WIDTH, vb.pp("attention.output.dense"))?,
            fc1: linear(WIDTH, 3072, vb.pp("intermediate.dense"))?,
            fc2: linear(3072, WIDTH, vb.pp("output.dense"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let normalized = self.norm1.forward(x)?;
        let heads = |linear: &Linear| -> candle_core::Result<Tensor> {
            linear
                .forward(&normalized)?
                .reshape((1, TOKENS, HEADS, HEAD_DIM))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = heads(&self.q)?;
        let k = heads(&self.k)?;
        let v = heads(&self.v)?;
        let scores = (q.matmul(&k.transpose(2, 3)?)? / (HEAD_DIM as f64).sqrt())?;
        let weights = ops::softmax(&scores, candle_core::D::Minus1)?;
        let context = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, TOKENS, WIDTH))?;
        let residual = (x + self.out.forward(&context)?)?;
        let hidden = self
            .fc1
            .forward(&self.norm2.forward(&residual)?)?
            .gelu_erf()?;
        &residual + self.fc2.forward(&hidden)?
    }
}

pub struct Detector {
    cls: Tensor,
    positions: Tensor,
    projection: Linear,
    blocks: Vec<Block>,
    norm: LayerNorm,
    classifier: Linear,
}

#[derive(Clone, Copy, Debug)]
pub struct Scores {
    pub ai: f32,
    pub real: f32,
}

impl Scores {
    pub fn from_ai(ai: f32) -> Result<Self> {
        ensure!(
            ai.is_finite() && (0.0..=1.0).contains(&ai),
            "Invalid model score"
        );
        Ok(Self { ai, real: 1.0 - ai })
    }
    pub fn verdict(self) -> (&'static str, &'static str) {
        if self.ai >= 0.70 {
            ("Вероятно, ИИ", "ai")
        } else if self.ai <= 0.30 {
            ("Вероятно, фотография", "real")
        } else {
            ("Неопределённый результат", "uncertain")
        }
    }
}

impl Detector {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let vb = VarBuilder::from_slice_safetensors(bytes, DType::F32, &Device::Cpu)
            .context("Invalid ViT safetensors")?;
        let embeddings = vb.pp("vit.embeddings");
        let p = embeddings.pp("patch_embeddings.projection");
        let weight = p
            .get((WIDTH, 3, PATCH, PATCH), "weight")?
            .reshape((WIDTH, WIDTH))?;
        let projection = Linear::new(weight, Some(p.get(WIDTH, "bias")?));
        let mut blocks = Vec::with_capacity(12);
        for i in 0..12 {
            blocks.push(Block::new(vb.pp(format!("vit.encoder.layer.{i}")))?);
        }
        Ok(Self {
            cls: embeddings.get((1, 1, WIDTH), "cls_token")?,
            positions: embeddings.get((1, TOKENS, WIDTH), "position_embeddings")?,
            projection,
            blocks,
            norm: layer_norm(WIDTH, EPS, vb.pp("vit.layernorm"))?,
            classifier: linear(WIDTH, 2, vb.pp("classifier"))?,
        })
    }

    pub fn load(external: Option<&Path>) -> Result<Self> {
        if let Some(path) = external {
            let weights = crate::package::map_file(path)?;
            ensure!(
                weights.len() as u64 == crate::package::MODEL_SIZE,
                "Unexpected model size"
            );
            ensure!(
                crate::package::sha256(&weights) == crate::package::SHA256,
                "Incorrect model digest"
            );
            return Self::from_bytes(&weights);
        }
        let exe = std::env::current_exe()?;
        let mapped = crate::package::map_file(&exe)?;
        let weights = crate::package::embedded_model(&mapped)?;
        Self::from_bytes(weights)
    }

    pub fn predict(&self, rgb: &RgbImage) -> Result<Scores> {
        // HF ViTImageProcessor: 224x224 bilinear, RGB, rescale 1/255,
        // normalization mean/std=(0.5, 0.5, 0.5). No test-time tricks.
        let small = image::imageops::resize(rgb, 224, 224, image::imageops::FilterType::Triangle);
        let mut values = Vec::with_capacity(196 * WIDTH);
        for py in 0..14 {
            for px in 0..14 {
                for c in 0..3 {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            let p =
                                small.get_pixel((px * PATCH + dx) as u32, (py * PATCH + dy) as u32);
                            values.push(p[c] as f32 * (2.0 / 255.0) - 1.0);
                        }
                    }
                }
            }
        }
        let input = Tensor::from_vec(values, (1, 196, WIDTH), &Device::Cpu)?;
        let patches = self.projection.forward(&input)?;
        let mut hidden = Tensor::cat(&[&self.cls, &patches], 1)?.broadcast_add(&self.positions)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden)?;
        }
        let pooled = self
            .norm
            .forward(&hidden)?
            .narrow(1, 0, 1)?
            .reshape((1, WIDTH))?;
        let logits = self.classifier.forward(&pooled)?;
        let scores = ops::softmax(&logits, candle_core::D::Minus1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        ensure!(
            scores.len() == 2 && scores.iter().all(|v| v.is_finite()),
            "Invalid classifier output"
        );
        // Class 0 = REAL; class 1 = FAKE in pinned config.
        Scores::from_ai(scores[1])
    }
}
