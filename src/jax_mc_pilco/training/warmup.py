from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping as jtp
import optax
from beartype import beartype

from jax_mc_pilco.model_learning.codecs import (
    Decoder,
    Encoder,
    gaussian_sample,
    preprocess_image,
)
from jax_mc_pilco.model_learning.flow_model import LatentFlowWorldModel
from jax_mc_pilco.model_learning.types import (
    HiddenVec,
    Image,
    ImageU8,
    LatentVec,
    ObsBatch,
    PRNGKey,
    Scalar,
)

Autoencoder = tuple[Encoder, Decoder]
SampleObsFn = Callable[[PRNGKey], ObsBatch]
DeltaScale = jtp.Float[jtp.Array, " latent_dim"]


@jtp.jaxtyped(typechecker=beartype)
def _encode_sample(
    enc: Encoder, key: PRNGKey, img: ImageU8, hidden: HiddenVec
) -> tuple[Image, LatentVec]:
    """Preprocess one frame and draw a reparameterized posterior sample."""
    x = preprocess_image(img)
    mean, std = enc(x, hidden)
    return x, gaussian_sample(key, mean, std)


@jtp.jaxtyped(typechecker=beartype)
def _recon_nats(
    ae: Autoencoder, key: PRNGKey, img: ImageU8, hidden: HiddenVec
) -> Scalar:
    """Gaussian reconstruction NLL (up to a constant), summed over pixels."""
    enc, dec = ae
    x, z = _encode_sample(enc, key, img, hidden)
    rec = dec(jnp.concatenate([z, hidden]))
    loss: Scalar = 0.5 * jnp.sum((rec - x) ** 2)
    return loss


def _loss_fn(ae: Autoencoder, key: PRNGKey, obs: ObsBatch, hidden: HiddenVec) -> Scalar:
    flat = obs.reshape(-1, *obs.shape[2:])                  # (B*T, C, H, W)
    keys = jax.random.split(key, flat.shape[0])
    per_frame = jax.vmap(_recon_nats, in_axes=(None, 0, 0, None))(ae, keys, flat, hidden)
    loss: Scalar = jnp.mean(per_frame)
    return loss


@eqx.filter_jit
def _train_step(
    ae: Autoencoder,
    opt_state: optax.OptState,
    opt: optax.GradientTransformation,
    key: PRNGKey,
    obs: ObsBatch,
    hidden: HiddenVec,
) -> tuple[Autoencoder, optax.OptState, Scalar]:
    loss, grads = eqx.filter_value_and_grad(_loss_fn)(ae, key, obs, hidden)
    updates, opt_state = opt.update(grads, opt_state, eqx.filter(ae, eqx.is_inexact_array))
    ae = eqx.apply_updates(ae, updates)
    return ae, opt_state, loss


@eqx.filter_jit
def _batch_latents(
    enc: Encoder, key: PRNGKey, obs: ObsBatch, hidden: HiddenVec
) -> tuple[jtp.Float[jtp.Array, "B Tm1 latent_dim"], jtp.Float[jtp.Array, "B T latent_dim"]]:
    """Sampled latents for each sequence and their one-step deltas."""
    b, t = obs.shape[:2]
    flat = obs.reshape(b * t, *obs.shape[2:])
    keys = jax.random.split(key, b * t)
    _, z = jax.vmap(_encode_sample, in_axes=(None, 0, 0, None))(enc, keys, flat, hidden)
    z = z.reshape(b, t, -1)
    return z[:, 1:] - z[:, :-1], z


def warmup_encoder(
    key: PRNGKey,
    world_model: LatentFlowWorldModel,
    sample_obs_fn: SampleObsFn,
    num_steps: int = 2000,
    lr: float = 3e-4,
    stats_batches: int = 20,
    min_scale: float = 1e-3,
) -> tuple[Autoencoder, DeltaScale]:
    """Reconstruction-only warmup; returns the trained (encoder, decoder) and a
    per-dim estimate of the one-step latent delta std for `init_delta_scale`."""
    hidden: HiddenVec = jnp.zeros((world_model.dynamics.memory.hidden_size,))
    ae: Autoencoder = (world_model.encoder, world_model.decoder)

    opt = optax.chain(optax.clip_by_global_norm(100.0), optax.adam(lr))
    opt_state = opt.init(eqx.filter(ae, eqx.is_inexact_array))

    for step in range(num_steps):
        key, k_data, k_step = jax.random.split(key, 3)
        ae, opt_state, loss = _train_step(ae, opt_state, opt, k_step, sample_obs_fn(k_data), hidden)
        if step % 200 == 0:
            print(f"[warmup {step}] recon nats: {float(loss):.1f}")

    enc, _ = ae
    dz_chunks: list[jax.Array] = []
    z_chunks: list[jax.Array] = []
    for _ in range(stats_batches):
        key, k_data, k_step = jax.random.split(key, 3)
        dz, z = _batch_latents(enc, k_step, sample_obs_fn(k_data), hidden)
        dz_chunks.append(dz.reshape(-1, dz.shape[-1]))
        z_chunks.append(z.reshape(-1, z.shape[-1]))
    dz_all = jnp.concatenate(dz_chunks)
    z_all = jnp.concatenate(z_chunks)

    delta_scale: DeltaScale = jnp.maximum(dz_all.std(axis=0), min_scale)
    print(
        f"latent std: {float(z_all.std(axis=0).mean()):.3f} | "
        f"delta scale mean/min/max: {float(delta_scale.mean()):.3f} / "
        f"{float(delta_scale.min()):.3f} / {float(delta_scale.max()):.3f}"
    )
    return ae, delta_scale
