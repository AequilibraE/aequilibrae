"""Give quartodoc attribute rows a target when there is no separate detail section."""

from quartodoc.layout import DocAttribute
from quartodoc.renderers import MdRenderer


class Renderer(MdRenderer):
    style = "aequilibrae"

    def summarize(self, el, *args, **kwargs):
        if isinstance(el, DocAttribute) and not args and "path" not in kwargs:
            name = f"[`{el.name}`]{{#{el.anchor}}}"
            return self._summary_row(name, self.summarize(el.obj))
        return super().summarize(el, *args, **kwargs)
