"""Read a PyTorch .pt checkpoint without torch (zip + restricted unpickler + numpy)."""
import pickle, sys, zipfile
import numpy as np

DTYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
          "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_, "BFloat16Storage": None}

class _Storage:
    def __init__(self, kind, key): self.kind, self.key = kind, key

def load(path):
    zf = zipfile.ZipFile(path)
    root = zf.namelist()[0].split("/")[0]
    def tensor(storage, offset, size, stride, *rest):
        dtype = DTYPES[storage.kind]
        raw = np.frombuffer(zf.read(f"{root}/data/{storage.key}"), dtype=dtype)
        if not size:
            return raw[offset].copy()
        itemsize = raw.itemsize
        return np.lib.stride_tricks.as_strided(raw[offset:], shape=size,
                                               strides=[s * itemsize for s in stride]).copy()
    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2": return tensor
            if module == "torch._utils" and name == "_rebuild_parameter": return lambda t, *a: t
            if module == "collections" and name == "OrderedDict":
                import collections; return collections.OrderedDict
            if module == "torch" and name.endswith("Storage"): return name
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        def persistent_load(self, pid):
            _, kind, key, *_ = pid
            return _Storage(kind if isinstance(kind, str) else kind.__name__, key)
    return U(zf.open(f"{root}/data.pkl")).load()

if __name__ == "__main__":
    ck = load(sys.argv[1])
    print({k: (type(v).__name__) for k, v in ck.items()})
    print(ck.get("config"))
    for k, v in ck["network"].items():
        print(k, v.shape, v.dtype, float(np.abs(v).mean()))
