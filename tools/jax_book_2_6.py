"""CPU companion to the torch.func example."""
import jax
import jax.numpy as jnp

def loss(w):
    return (2*w-4)**2/2

if __name__ == "__main__":
    slopes = jax.jit(jax.vmap(jax.grad(loss)))
    result = slopes(jnp.array([1., 2., 3.])).block_until_ready()
    assert result.tolist() == [-4., 0., 4.]
    print(jax.__version__, jax.default_backend(), result.tolist())
