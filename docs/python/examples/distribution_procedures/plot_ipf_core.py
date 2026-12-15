# %% [raw]
# ---
# title: "Running IPF with a NumPy array"
# description: "Balance a matrix from growth factors with the NumPy-based IPF core."
# categories: [Distribution]
# ---

# %% [markdown]
# In this example, we show how to use `aequilibrae.distribution.cython.ipf_core`, a high-performance
# alternative for all those who want to (re)balance values within a matrix making direct use of
# growth factors. `ipf_core` was built to suit countless applications rather than being limited
# to trip distribution.
#
# We demonstrate the usage of `ipf_core` with a 4x4 matrix with 64-bit data, which is indeed very
# small. Additionally, a more comprehensive discussion of the algorithm's performance
# with a 32-bit or 64-bit seed matrices is provided in
# [IPF benchmark](../../../concepts/ipf-benchmark.ipynb).
#
# The data used in this example comes from Table 5.6 in
# [Ortúzar & Willumsen (2011)](https://www.wiley.com/en-us/Modelling+Transport%2C+4th+Edition-p-9780470760390).

# %% [markdown]
# ::: {.ae-related title="References"}
# * [IPF benchmark](../../../concepts/ipf-benchmark.ipynb)
# :::

# %% [markdown]
# ::: {.ae-related title="Used in this example"}
# - `aequilibrae.distribution.cython.ipf_core.ipf_core`
# - `aequilibrae.distribution.cython.ipf_core.ipf_factors`
# :::

# %%
# Imports
import numpy as np

from aequilibrae.distribution.cython import ipf_core as ipf

# %%
seed = np.array([[5, 50, 100, 200], [50, 5, 100, 300], [50, 100, 5, 100], [100, 200, 250, 20]], dtype="float64")
future_prod = np.array([400, 460, 400, 702], dtype="float64")
future_attr = np.array([260, 400, 500, 802], dtype="float64")

# %% [markdown]
# Given our use of default parameter values in the other application of IPF, we should set
# `tolerance` value to obtain the same result.

# %%
matrix = seed.copy()
num_iter, gap = ipf.ipf_core(matrix, future_prod, future_attr, tolerance=0.0001)

# %% [markdown]
# Let's print our updated matrix

# %%
print(matrix)

# %% [markdown]
# `ipf_core` updates the matrix in place. The results match
# [Running IPF without an AequilibraE model](ipf_without_model.ipynb)
# because `Ipf` uses the same function.
#
# ## Get the balancing factors
#
# The [IPF update](https://github.com/AequilibraE/aequilibrae/pull/874) added `ipf_factors`
# after 2.0.0rc2. If available, it computes the factors without changing the seed.
# Multiplying each row and column by its factor gives the same balanced matrix.

# %%
if hasattr(ipf, "ipf_factors"):
    row_factors, column_factors, num_iter, gap = ipf.ipf_factors(seed, future_prod, future_attr, tolerance=0.0001)
    balanced = row_factors[:, None] * seed * column_factors[None, :]
    assert np.allclose(balanced, matrix)
