# %% [raw]
# ---
# title: "Logging to terminal"
# description: "Configure AequilibraE's logging so messages print cleanly in a terminal or notebook."
# categories: [Project]
# ---

# %% [markdown]
# This example demonstrates how to configure and use the logging system in AequilibraE.
#
# For details of the logging setup used with AequilibraE see [Logging](../../../technical/logging.qmd).
#
# AequilibraE uses the standard Python `logging` module, but with specific configurations to ensure compatibility with:
#
# 1. Progress bars (tqdm), so logs do not break the visual bars in the terminal/notebook.
#
# 2. QGIS integration.
#
# 3. Multithreaded C++/Cython extensions.

# %% [markdown]
# ## Basic configuration
# By default, AequilibraE does not configure the root logger to avoid interfering with
# other libraries or your own script's settings. To see AequilibraE logs in your
# terminal or notebook, you should use the provided helper.

# %%
import logging
from aequilibrae.utils import basic_config

# %% [markdown]
# This helper installs a custom StreamHandler that writes to `stdout` via `tqdm.write`,
# ensuring that log messages print cleanly above active progress bars.

# %%
# Configure logging to INFO level
handler = basic_config(level=logging.INFO)

# Now we can log
logger = logging.getLogger("aequilibrae")
logger.info("This is a standard info message.")

# %% [markdown]
# ## How it works
# When [utils.basic_config](`aequilibrae.utils.basic_config`) is called:
#
# 1. It sets the level for the `"aequilibrae"` logger.
# 2. It sets `logger.propagate = False`. This prevents AequilibraE logs from bubbling up
#    to the root logger. This is crucial because standard root handlers might print directly
#    to streams that conflict with the terminal-based progress bars.
# 3. It attaches an `aequilibrae.utils.logging_utils.AequilibraEStreamHandler` which preserves the terminal-based
#    progress bars.
#
# You can customise the format and stream:

# %%
logger.removeHandler(handler)
basic_config(level=logging.DEBUG, format="%(levelname)s: %(message)s")
logger.debug("This is a debug message with a custom format.")

# %% [markdown]
# Note that we removed the first handler that `basic_config` added otherwise the message will appear twice. If the
# `"aequilibrae"` has any handlers writing to standard out or standard error then `basic_config` will do not do
# anything.

# %% [markdown]
# ## Configuring specific modules
# All AequilibraE logging happens under the `"aequilibrae"` namespace. You can fine-tune
# logging for specific modules if you want to debug only one part of the system.

# %%
# Example: Turn on DEBUG logging only for the paths module
paths_logger = logging.getLogger("aequilibrae.routing")
paths_logger.setLevel(logging.DEBUG)

# %% [markdown]
# The parent `"aequilibrae"` logger might be set to WARNING, but this specific module
# will now output DEBUG messages.

# %% [markdown]
# ## Scenario-based logging
# AequilibraE Projects handle logging automatically when switching scenarios.
#
# When you open a project, the Project
# attaches a specific `FileHandler` to the logger.
#
# * **One Log per Scenario:** If you run multiple scenarios, AequilibraE automatically
#   switches the log file handler to a new file located in the scenario directory.
# * **Auto-Switching:** You do not need to manually close or remove handlers; the
#   logging system handles the rotation to ensure logs from scenario A don't end up in scenario B's file.
