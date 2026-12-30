"""Shows strapdown's logs in the Rerun viewer.

The format of a log knows nothing of Rerun: `strapdown_viewer.log` reads it, `strapdown_viewer.scene` turns it into what
Rerun shows, and `strapdown_viewer.layout` arranges that. Another program can log things of its own on channels that
begin with `/extra/`. They are shown as plots without any code, and a `Dashboard` can add views for them.
"""

from strapdown_viewer.command import Dashboard, run
from strapdown_viewer.scene import Handler, Scene, Vehicle

__all__ = ["Dashboard", "Handler", "Scene", "Vehicle", "run"]
