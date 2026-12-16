"""Local HIP IPC allocation and guarded BF16 Torch views."""

import ctypes as c
from math import prod

import torch

MAX_SLAB_BYTES = 512 * 1024**2


class _Handle(c.Structure):
    _fields_ = [("data", c.c_ubyte * 64)]


class _Device(c.Structure):
    _fields_ = [("kind", c.c_int32), ("ordinal", c.c_int32)]


class _DType(c.Structure):
    _fields_ = [("code", c.c_uint8), ("bits", c.c_uint8), ("lanes", c.c_uint16)]


class _Tensor(c.Structure):
    _fields_ = [
        ("data", c.c_void_p), ("device", _Device), ("ndim", c.c_int32), ("dtype", _DType),
        ("shape", c.POINTER(c.c_int64)), ("strides", c.POINTER(c.c_int64)), ("byte_offset", c.c_uint64),
    ]


class _Managed(c.Structure):
    pass


_Delete = c.CFUNCTYPE(None, c.POINTER(_Managed))
_Managed._fields_ = [("tensor", _Tensor), ("context", c.c_void_p), ("deleter", _Delete)]
_capsule_new = c.pythonapi.PyCapsule_New
_capsule_new.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p]
_capsule_new.restype = c.py_object
_views: dict[int, tuple[_Managed, c.Array, "HipIpcSlab"]] = {}


@_Delete
def _drop_view(handle: c.POINTER(_Managed)) -> None:
    entry = _views.pop(c.addressof(handle.contents), None)
    if entry is not None:
        entry[2]._view_active = False


class HipIpcSlab:
    """Own either a dedicated allocation or one mapping. Never free the other's memory."""

    def __init__(self, shape: tuple[int, ...], device: torch.device, *, handle: bytes | None = None) -> None:
        if (not torch.version.hip or device.type != "cuda" or device.index is None
                or torch.cuda.current_device() != device.index):
            raise ValueError("IPC requires the selected ROCm device to be current")
        if not shape or min(shape) <= 0 or prod(shape) * 2 > MAX_SLAB_BYTES:
            raise ValueError("invalid IPC allocation shape")
        if handle is not None and len(handle) != c.sizeof(_Handle):
            raise ValueError("invalid HIP IPC handle size")

        self._rt = c.CDLL("libamdhip64.so.7")
        self._rt.hipMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        self._rt.hipFree.argtypes = [c.c_void_p]
        self._rt.hipIpcGetMemHandle.argtypes = [c.POINTER(_Handle), c.c_void_p]
        self._rt.hipIpcOpenMemHandle.argtypes = [c.POINTER(c.c_void_p), _Handle, c.c_uint]
        self._rt.hipIpcCloseMemHandle.argtypes = [c.c_void_p]
        self._rt.hipGetErrorName.argtypes = [c.c_int]
        self._rt.hipGetErrorName.restype = c.c_char_p
        self.shape = shape
        self.device = device
        self.nbytes = prod(shape) * 2  # BF16.
        self._ptr = c.c_void_p()
        self._imported = handle is not None
        self._view_active = False
        if handle is None:
            self._check(self._rt.hipMalloc(c.byref(self._ptr), self.nbytes), "hipMalloc")
        else:
            self._check(self._rt.hipIpcOpenMemHandle(c.byref(self._ptr), _Handle.from_buffer_copy(handle), 1),
                        "hipIpcOpenMemHandle")

    def _check(self, status: int, action: str) -> None:
        if status:
            name = self._rt.hipGetErrorName(status)
            raise RuntimeError(f"{action} failed: {name.decode() if name else status}")

    def tensor(self) -> torch.Tensor:
        """Return one storage view. The slab cannot close until every alias dies."""
        if not self._ptr.value or self._view_active:
            raise RuntimeError("IPC allocation is closed or already has a Torch view")
        shape = (c.c_int64 * len(self.shape))(*self.shape)
        # kDLROCM=10, kDLBfloat=4, a null stride pointer specifies compact row-major storage.
        desc = _Managed(
            _Tensor(self._ptr, _Device(10, self.device.index), len(self.shape), _DType(4, 16, 1),
                    shape, None, 0),
            None, _drop_view,
        )
        address = c.addressof(desc)
        _views[address] = (desc, shape, self)
        self._view_active = True
        try:
            view = torch.from_dlpack(_capsule_new(address, b"dltensor", None))
        except BaseException:
            _views.pop(address, None)
            self._view_active = False
            raise
        if view.data_ptr() != self._ptr.value or view.device != self.device:
            raise RuntimeError("Torch IPC view did not alias the local HIP pointer")
        return view

    def export_handle(self) -> bytes:
        if self._imported or not self._ptr.value:
            raise RuntimeError("only the live exporter may publish a HIP handle")
        torch.cuda.synchronize(self.device)
        handle = _Handle()
        self._check(self._rt.hipIpcGetMemHandle(c.byref(handle), self._ptr), "hipIpcGetMemHandle")
        return bytes(handle)

    def close(self) -> None:
        if not self._ptr.value:
            return
        if self._view_active:
            raise RuntimeError("cannot close a HIP IPC slab with live Torch views")
        torch.cuda.synchronize(self.device)
        if self._imported:
            self._check(self._rt.hipIpcCloseMemHandle(self._ptr), "hipIpcCloseMemHandle")
        else:
            self._check(self._rt.hipFree(self._ptr), "hipFree")
        self._ptr = c.c_void_p()
