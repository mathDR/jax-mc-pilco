from collections.abc import Callable

import jaxtyping as jtp

Scalar = jtp.Float[jtp.Array, ""]
StateVec = jtp.Float[jtp.Array, " state_dim"]
LatentVec = jtp.Float[jtp.Array, " latent_dim"]
ActionVec = jtp.Float[jtp.Array, " action_dim"]
HiddenVec = jtp.Float[jtp.Array, " hidden_dim"]
PRNGKey = jtp.Key[jtp.Array, ""]
ObsBatch = jtp.UInt8[jtp.Array, "B T C H W"]   # uint8 frames, batch of sequences
ImageU8 = jtp.UInt8[jtp.Array, "C H W"]
Image = jtp.Float[jtp.Array, "C H W"]
SampleObsFn = Callable[[PRNGKey], ObsBatch]
