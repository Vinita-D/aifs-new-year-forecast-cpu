"""Let AIFS load and run on CPU without flash-attn.
1) A placeholder 'flash_attn' module so the checkpoint can be unpickled.
2) After loading, switch every attention layer to PyTorch SDPA."""
import sys, types, importlib.abc, importlib.machinery

class _Dummy:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): raise RuntimeError("flash_attn placeholder called: attention was not switched to SDPA")

class _StubModule(types.ModuleType):
    __version__ = "2.7.4"
    __path__ = []
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        return _Dummy

class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "flash_attn" or fullname.startswith("flash_attn."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
    def create_module(self, spec): return _StubModule(spec.name)
    def exec_module(self, module): pass

def install_stub():
    try:
        import flash_attn  # real one available: do nothing
        if not isinstance(flash_attn, _StubModule): return False
    except Exception:
        pass
    sys.meta_path.insert(0, _Finder())
    return True

def use_sdpa(model):
    n = 0
    for m in model.modules():
        if hasattr(m, "attention_implementation") and hasattr(m, "set_attention_function"):
            m.attention_implementation = "scaled_dot_product_attention"
            m.set_attention_function()
            n += 1
    return n
