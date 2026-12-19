### Equinox Module that acts as a world model given actions."""
import typing

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping as jtp
from beartype import beartype
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import AbstractDistribution, MultivariateNormal, Transformed
from flowjax.flows import masked_autoregressive_flow
from paramax import NonTrainable, non_trainable, unwrap

from jax_mc_pilco.model_learning.codecs import Decoder, Encoder, Image, gaussian_log_prob, gaussian_sample

StateVec = jtp.Float[jtp.Array, " state_dim"]
LatentVec = jtp.Float[jtp.Array, " latent_dim"]
ActionVec = jtp.Float[jtp.Array, " action_dim"]
HiddenVec = jtp.Float[jtp.Array, " hidden_dim"]
PRNGKey = jtp.Key[jtp.Array, ""]

EPSILON = 1e-5


class ConditionalMVN(AbstractDistribution):
    """Multivariate normal base distribution whose loc and covariance
    (via its Cholesky factor) are produced from the conditioning variable.
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...]
    mlp: eqx.nn.MLP
    dim: int = eqx.field(static=True)
    max_loc: float = eqx.field(static=True)
    max_scale: float = eqx.field(static=True)
    tril_rows: jtp.Int[jtp.Array, " n_offdiag"]
    tril_cols: jtp.Int[jtp.Array, " n_offdiag"]

    def __init__(
        self,
        key: jtp.Key[jtp.Array, ""],
        dim: int,
        cond_dim: int,
        width_size: int = 32,
        depth: int = 2,
        max_loc: float = 4.0,
        max_scale: float = 2.0,
    ) -> None:
        self.shape = (dim,)
        self.cond_shape: tuple[int, ...] = (cond_dim,)
        self.dim = dim
        self.max_loc = max_loc
        self.max_scale = max_scale
        n_offdiag = dim * (dim - 1) // 2
        out_size = 2 * dim + n_offdiag  # loc, chol-diag, chol-off-diag
        self.mlp = eqx.nn.MLP(
            in_size=cond_dim,
            out_size=out_size,
            width_size=width_size,
            depth=depth,
            key=key,
        )
        rows, cols = jnp.tril_indices(dim, k=-1)
        self.tril_rows = non_trainable(rows)
        self.tril_cols = non_trainable(cols)

    def _loc_and_chol(
        self,
        condition: jtp.Float[jtp.Array, " cond_dim"] | None,
    ) -> tuple[jtp.Float[jtp.Array, " dim"], jtp.Float[jtp.Array, "dim dim"]]:
        out: jtp.Float[jtp.Array, " out_size"] = self.mlp(typing.cast(jtp.Array, condition))
        loc_raw, diag_raw, off_diag_raw = jnp.split(out, (self.dim, 2 * self.dim))
        # Bound loc and Cholesky factors so base samples stay within the spline's active [-8, 8] interval
        loc = self.max_loc * jnp.tanh(loc_raw / self.max_loc)
        diag = 1e-4 + (self.max_scale - 1e-4) * jax.nn.sigmoid(diag_raw)
        off_diag = self.max_scale * jnp.tanh(off_diag_raw / self.max_scale)
        rows = unwrap(self.tril_rows)
        cols = unwrap(self.tril_cols)
        L = jnp.zeros((self.dim, self.dim), dtype=out.dtype)
        L = L.at[rows, cols].set(off_diag)
        L = L + jnp.diag(diag)
        return loc, L

    def _log_prob(
        self,
        x: jtp.Float[jtp.Array, " dim"],
        condition: jtp.Float[jtp.Array, " cond_dim"] | None = None,
    ) -> jtp.Float[jtp.Array, ""]:
        loc, L = self._loc_and_chol(condition)
        y = jax.scipy.linalg.solve_triangular(L, x - loc, lower=True)
        log_det = jnp.sum(jnp.log(jnp.diag(L)))
        quad = jnp.sum(y**2)
        return -0.5 * quad - log_det - 0.5 * self.dim * jnp.log(2.0 * jnp.pi)

    def _sample(
        self,
        key: jtp.Key[jtp.Array, ""],
        condition: jtp.Float[jtp.Array, " cond_dim"] | None = None,
    ) -> jtp.Float[jtp.Array, " dim"]:
        loc, L = self._loc_and_chol(condition)
        z = jax.random.normal(key, (self.dim,), dtype=L.dtype)
        return loc + L @ z


class FlowDynamicsWithState(eqx.Module):
    """
    Conditional Normalizing Flow dynamics model with GRUCell for recurrent memory.
    """

    flow: Transformed
    memory: eqx.nn.GRUCell
    state_mean: StateVec | NonTrainable
    state_std: StateVec | NonTrainable
    delta_mean: StateVec | NonTrainable
    delta_std: StateVec | NonTrainable

    def __init__(
        self,
        key: PRNGKey,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        flow_layers: int = 4,
        *,
        state_mean: StateVec | None = None,
        state_std: StateVec| None = None,
        delta_mean: StateVec | None = None,
        delta_std: StateVec| None = None,
        base_flow: Transformed | None = None,
    ):
        cond_dim = state_dim + action_dim
        if state_mean is None:
            state_mean = jnp.zeros((state_dim,))
        if state_std is None:
            state_std = jnp.ones((state_dim,))
        if delta_mean is None:
            delta_mean = jnp.zeros((state_dim,))
        if delta_std is None:
            delta_std = jnp.ones((state_dim,))
        self.state_mean = non_trainable(state_mean)
        self.state_std = non_trainable(jnp.where(state_std < 1e-6, 1.0, state_std))
        self.delta_mean = non_trainable(delta_mean)
        self.delta_std = non_trainable(jnp.where(delta_std < 1e-6, 1.0, delta_std))

        memory_key, norm_flow_key = jax.random.split(key, 2)
        self.memory = eqx.nn.GRUCell(input_size=cond_dim, hidden_size=hidden_dim, key=memory_key)
        if base_flow is None:
            base_flow = masked_autoregressive_flow(
                key=norm_flow_key,
                base_dist=MultivariateNormal(loc=jnp.zeros(state_dim), covariance=jnp.eye(state_dim)),
                cond_dim=hidden_dim,
                transformer=RationalQuadraticSpline(knots=12, interval=8, min_derivative=1e-2),
                flow_layers=flow_layers,
                invert=True,
                nn_depth=2,
            )
        self.flow = base_flow

    @jtp.jaxtyped(typechecker=beartype)
    def normalize_state(self, state: StateVec) -> StateVec:
        ret_array: jax.Array = (state - unwrap(self.state_mean)) / unwrap(self.state_std)
        return ret_array

    @jtp.jaxtyped(typechecker=beartype)
    def unnormalize_state(self, norm_state: StateVec) -> StateVec:
        ret_array: jax.Array = norm_state * unwrap(self.state_std) + unwrap(self.state_mean)
        return ret_array

    @jtp.jaxtyped(typechecker=beartype)
    def step_hidden(
        self,
        prev_state: StateVec,
        prev_action: ActionVec,
        prev_hidden: HiddenVec,
    ) -> HiddenVec:
        """Advance recurrent hidden state using normalized state and action."""
        norm_state = self.normalize_state(prev_state)
        context = jnp.concatenate([norm_state, prev_action])
        new_hidden: HiddenVec = self.memory(context, prev_hidden)
        return new_hidden


    @jtp.jaxtyped(typechecker=beartype)
    def sample(
        self,
        key: PRNGKey,
        prev_state: StateVec,
        prev_action: ActionVec,
        prev_hidden: HiddenVec,
    ) -> StateVec:
        next_state, _ = self.predict_next_state_and_hidden(key, prev_state, prev_action, prev_hidden)
        return next_state

    @jtp.jaxtyped(typechecker=beartype)
    def predict_next_state_and_hidden(
        self,
        key: PRNGKey,
        prev_state: StateVec,
        prev_action: ActionVec,
        prev_hidden: HiddenVec,
    ) -> tuple[StateVec, HiddenVec]:
        """Samples a structural residual transition delta and adds it to s_t."""
        next_hidden = self.step_hidden(prev_state, prev_action, prev_hidden)
        norm_state_delta: StateVec = self.flow.sample(key, (), next_hidden)
        delta_std: StateVec = unwrap(self.delta_std)
        delta_mean: StateVec = unwrap(self.delta_mean)
        state_delta = norm_state_delta * delta_std + delta_mean
        next_state: StateVec = prev_state + state_delta
        return next_state, next_hidden

    @jtp.jaxtyped(typechecker=beartype)
    def log_prob(
        self,
        prev_state: StateVec,
        next_state: StateVec,
        hidden: HiddenVec,
    ) -> jtp.Float[jtp.Array, ""]:
        """Calculates exact log-likelihood of the normalized state delta given hidden."""
        delta_std: StateVec = unwrap(self.delta_std)
        delta_mean: StateVec = unwrap(self.delta_mean)
        norm_delta = ((next_state - prev_state) - delta_mean) / delta_std
        lp: jtp.Float[jtp.Array, ""] = self.flow.log_prob(norm_delta, hidden) - jnp.sum(jnp.log(delta_std))
        return lp

class FlowDynamicsLatentState(eqx.Module):
    """
    Conditional Normalizing Flow dynamics model with GRUCell for recurrent memory.
    Operates on Latent states.
    """

    flow: Transformed
    memory: eqx.nn.GRUCell
    context_norm: eqx.nn.LayerNorm
    log_delta_scale: LatentVec | NonTrainable

    def __init__(
        self,
        key: PRNGKey,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        flow_layers: int = 4,
        init_delta_scale: float | LatentVec = 0.1,
        *,
        base_flow: Transformed | None = None,
    ):
        cond_dim = latent_dim + action_dim
        memory_key, norm_flow_key = jax.random.split(key, 2)
        self.context_norm = eqx.nn.LayerNorm(cond_dim)

        self.memory = eqx.nn.GRUCell(input_size=cond_dim, hidden_size=hidden_dim, key=memory_key)
        scale: LatentVec = jnp.broadcast_to(jnp.asarray(init_delta_scale), (latent_dim,))
        self.log_delta_scale = non_trainable(jnp.log(scale))

        self.flow = base_flow if base_flow is not None else masked_autoregressive_flow(
                key=norm_flow_key,
                base_dist=MultivariateNormal(loc=jnp.zeros(latent_dim), covariance=jnp.eye(latent_dim)),
                cond_dim=hidden_dim,
                transformer=RationalQuadraticSpline(knots=12, interval=8, min_derivative=1e-2),
                flow_layers=flow_layers,
                invert=True,
                nn_depth=2,
            )

    @jtp.jaxtyped(typechecker=beartype)
    def step_hidden(
        self,
        prev_latent: LatentVec,
        prev_action: ActionVec,
        prev_hidden: HiddenVec,
    ) -> HiddenVec:
        """Advance recurrent hidden state using state and action."""
        context = jnp.concatenate([prev_latent, prev_action])
        next_hidden: HiddenVec = self.memory(context, prev_hidden)
        return next_hidden

    @jtp.jaxtyped(typechecker=beartype)
    def predict_next_state_and_hidden(
        self,
        key: PRNGKey,
        prev_latent: LatentVec,
        prev_action: ActionVec,
        prev_hidden: HiddenVec,
    ) -> tuple[LatentVec, HiddenVec]:
        log_scale: LatentVec = unwrap(self.log_delta_scale)
        next_hidden = self.step_hidden(prev_latent, prev_action, prev_hidden)
        norm_delta: LatentVec = self.flow.sample(key, (), next_hidden)
        next_latent: LatentVec = prev_latent + norm_delta * jnp.exp(log_scale)
        return next_latent, next_hidden

    @jtp.jaxtyped(typechecker=beartype)
    def sample(self, key: PRNGKey, prev_latent: LatentVec, prev_action: ActionVec,
            prev_hidden: HiddenVec) -> LatentVec:
        next_latent, _ = self.predict_next_state_and_hidden(key, prev_latent, prev_action, prev_hidden)
        return next_latent

    @jtp.jaxtyped(typechecker=beartype)
    def log_prob(
        self,
        prev_latent: LatentVec,
        next_latent: LatentVec,
        hidden: HiddenVec,
    ) -> jtp.Float[jtp.Array, ""]:
        """Calculates exact log-likelihood of the state delta given hidden."""
        log_scale: LatentVec = unwrap(self.log_delta_scale)
        delta = (next_latent - prev_latent) / jnp.exp(log_scale)
        return self.flow.log_prob(delta, hidden) - jnp.sum(log_scale)

class LatentFlowWorldModel(eqx.Module):
    encoder: Encoder                  # posterior q(z | image, h)
    decoder: Decoder
    dynamics: FlowDynamicsLatentState # prior p(z' | z, h')
    reward_net: eqx.nn.Sequential
    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        action_dim: int,
        in_channels: int = 3,
        img_size: int = 64,
        conv_channels: int = 32,
        num_spatial_layers: int = 4,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        flow_layers: int = 4,
        init_delta_scale: float | LatentVec = 0.1,
        min_std: float = 0.1,
    ):
        self.latent_dim = latent_dim
        k_enc, k_dec, k_dyn, k_rew1, k_rew2 = jax.random.split(key, 5)
        self.encoder = Encoder(
            latent_dim=latent_dim,
            in_channels=in_channels,
            hid_channels=conv_channels,
            num_spatial_layers=num_spatial_layers,
            img_size=img_size,
            hidden_dim=hidden_dim,
            min_std=min_std,
            key=k_enc,
        )
        self.decoder = Decoder(
            in_dim=latent_dim + hidden_dim,
            out_channels=in_channels,
            hid_channels=conv_channels,
            num_spatial_layers=num_spatial_layers,
            img_size=img_size,
            key=k_dec,
        )
        self.dynamics = FlowDynamicsLatentState(
            key=k_dyn,
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            flow_layers=flow_layers,
            init_delta_scale=init_delta_scale,
        )
        self.reward_net = eqx.nn.Sequential((
            eqx.nn.Linear(latent_dim + hidden_dim, 256, key=k_rew1),
            eqx.nn.LayerNorm(256),
            eqx.nn.Lambda(jax.nn.silu),
            eqx.nn.Linear(256, 1, key=k_rew2),
        ))

    def step_hidden(self, prev_z: LatentVec, prev_action: ActionVec, prev_hidden: HiddenVec) -> HiddenVec:
        return self.dynamics.step_hidden(prev_z, prev_action, prev_hidden)

    def predict_next_state_and_hidden(
        self, key: PRNGKey, prev_z: LatentVec, prev_action: ActionVec, prev_hidden: HiddenVec,
    ) -> tuple[LatentVec, HiddenVec]:
        return self.dynamics.predict_next_state_and_hidden(key, prev_z, prev_action, prev_hidden)

    def prior_log_prob(self, prev_z: LatentVec, next_z: LatentVec, hidden: HiddenVec) -> jtp.Float[jtp.Array, ""]:
        return self.dynamics.log_prob(prev_z, next_z, hidden)

    def posterior_sample_and_log_prob(
        self, key: PRNGKey, image: Image, hidden: HiddenVec,
    ) -> tuple[LatentVec, jtp.Float[jtp.Array, ""]]:
        """image is already preprocessed (see preprocess_image)."""
        mean, std = self.encoder(image, hidden)
        z = gaussian_sample(key, mean, std)
        return z, gaussian_log_prob(z, mean, std)

    def decode_obs(self, z: LatentVec, hidden: HiddenVec) -> Image:
        return self.decoder(jnp.concatenate([z, hidden]))

    def predict_reward(self, z: LatentVec, hidden: HiddenVec) -> jtp.Float[jtp.Array, ""]:
        return jnp.squeeze(self.reward_net(jnp.concatenate([z, hidden])), axis=-1)
