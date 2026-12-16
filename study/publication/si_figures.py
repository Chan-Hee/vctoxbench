"""Generate individual or all online figures, always at the final journal width."""
import importlib,sys
keys=sys.argv[1:] or [f'S{k}' for k in range(1,33)]
for key in keys:
    idx=int(key.lstrip('S'))
    mod=next(m for n,m in [(5,'si_design'),(15,'si_models'),(24,'si_biology'),(32,'si_extensions')] if idx<=n)
    getattr(importlib.import_module(mod),'fig'+str(idx))()

