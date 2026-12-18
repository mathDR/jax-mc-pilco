from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping as jtp
from beartype import beartype

PRNGKey = jtp.Key[jtp.Array, ""]
Image = jtp.Float[jtp.Array, "C H W"]
LatentVec = jtp.Float[jtp.Array, " latent_dim"]
HiddenVec = jtp.Float[jtp.Array, " hidden_dim"]


def preprocess_image(img_uint8: jtp.UInt8[jtp.Array, "C H W"]) -> Image:
    """uint8 [0, 255] -> float [-0.5, 0.5], as in DreamerV3."""
    return img_uint8.astype(jnp.float32) / 255.0 - 0.5


class ConvBlock(eqx.Module):
    conv: eqx.nn.Conv2d
    norm: eqx.nn.GroupNorm
    activation: Callable[[jax.Array], jax.Array] = eqx.field(static=True)

    def __init__(self, in_channels: int, out_channels: int, *, key: PRNGKey):
        self.conv = eqx.nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, key=key)
        self.norm = eqx.nn.GroupNorm(groups=min(8, out_channels), channels=out_channels)
        self.activation = jax.nn.silu

    def __call__(self, x: jtp.Float[jtp.Array, "C H W"]) -> jtp.Float[jtp.Array, "OutC NewH NewW"]:
        return self.activation(self.norm(self.conv(x)))


class DeconvBlock(eqx.Module):
    deconv: eqx.nn.ConvTranspose2d
    norm: eqx.nn.GroupNorm
    activation: Callable[[jax.Array], jax.Array] = eqx.field(static=True)

    def __init__(self, in_channels: int, out_channels: int, *, key: PRNGKey):
        # kernel 3, stride 2, padding 1, output_padding 1  ->  exactly 2x upsampling
        self.deconv = eqx.nn.ConvTranspose2d(
            in_channels, out_channels, 3, stride=2, padding=1, output_padding=1, key=key
        )
        self.norm = eqx.nn.GroupNorm(groups=min(8, out_channels), channels=out_channels)
        self.activation = jax.nn.silu

    def __call__(self, x: jtp.Float[jtp.Array, "C H W"]) -> jtp.Float[jtp.Array, "OutC NewH NewW"]:
        return self.activation(self.norm(self.deconv(x)))


class Encoder(eqx.Module):
    """q(z | image, hidden) = N(mean, std), diagonal Gaussian."""

    blocks: list[ConvBlock]
    head: eqx.nn.MLP
    min_std: float = eqx.field(static=True)

    def __init__(
        self,
        latent_dim: int,
        in_channels: int = 3,
        hid_channels: int = 32,
        num_spatial_layers: int = 4,
        img_size: int = 64,
        hidden_dim: int = 0,  # 0 -> posterior ignores the recurrent hidden state
        min_std: float = 0.1,
        *,
        key: PRNGKey,
    ):
        keys = jax.random.split(key, num_spatial_layers + 1)
        chans = [in_channels] + [hid_channels * 2**i for i in range(num_spatial_layers)]
        self.blocks = [ConvBlock(chans[i], chans[i + 1], key=keys[i]) for i in range(num_spatial_layers)]
        spatial = img_size // 2**num_spatial_layers
        flat_dim = chans[-1] * spatial * spatial
        self.head = eqx.nn.MLP(
            in_size=flat_dim + hidden_dim,
            out_size=2 * latent_dim,
            width_size=256,
            depth=1,
            activation=jax.nn.silu,
            key=keys[-1],
        )
        self.min_std = min_std

    @jtp.jaxtyped(typechecker=beartype)
    def __call__(
        self, x: Image, hidden: HiddenVec | None = None
    ) -> tuple[LatentVec, LatentVec]:
        for block in self.blocks:
            x = block(x)
        feat = jnp.ravel(x)
        if hidden is not None:
            feat = jnp.concatenate([feat, hidden])
        mean, raw_std = jnp.split(self.head(feat), 2)
        std = jax.nn.softplus(raw_std) + self.min_std  # strictly positive, floored
        return mean, std


class Decoder(eqx.Module):
    top_channels: int = eqx.field(static=True)
    spatial_init: int = eqx.field(static=True)
    proj: eqx.nn.Linear
    blocks: list[DeconvBlock]
    readout: eqx.nn.Conv2d

    def __init__(
        self,
        in_dim: int,  # latent_dim + hidden_dim
        out_channels: int = 3,
        hid_channels: int = 32,
        num_spatial_layers: int = 4,
        img_size: int = 64,
        *,
        key: PRNGKey,
    ):
        self.spatial_init = img_size // 2**num_spatial_layers
        self.top_channels = hid_channels * 2 ** (num_spatial_layers - 1)
        keys = jax.random.split(key, num_spatial_layers + 2)

        # Mirror of the encoder: 256 -> 128 -> 64 -> 32 -> 32 (for hid=32, 4 layers)
        chans = [self.top_channels]
        for _ in range(num_spatial_layers):
            chans.append(max(hid_channels, chans[-1] // 2))

        self.proj = eqx.nn.Linear(in_dim, self.top_channels * self.spatial_init**2, key=keys[0])
        self.blocks = [DeconvBlock(chans[i], chans[i + 1], key=keys[i + 1]) for i in range(num_spatial_layers)]
        self.readout = eqx.nn.Conv2d(chans[-1], out_channels, 1, key=keys[-1])

    @jtp.jaxtyped(typechecker=beartype)
    def __call__(self, latent_and_hidden: jtp.Float[jtp.Array, " in_dim"]) -> Image:
        x = jax.nn.silu(self.proj(latent_and_hidden))
        x = jnp.reshape(x, (self.top_channels, self.spatial_init, self.spatial_init))
        for block in self.blocks:
            x = block(x)
        return self.readout(x)  # mean of a unit-variance Gaussian -> MSE loss


def gaussian_sample(key: PRNGKey, mean: LatentVec, std: LatentVec) -> LatentVec:
    return mean + std * jax.random.normal(key, mean.shape)  # reparameterized


def gaussian_log_prob(z: LatentVec, mean: LatentVec, std: LatentVec) -> jtp.Float[jtp.Array, ""]:
    return jnp.sum(-0.5 * ((z - mean) / std) ** 2 - jnp.log(std) - 0.5 * jnp.log(2 * jnp.pi))
