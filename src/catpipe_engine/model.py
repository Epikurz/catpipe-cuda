"""Load trusted SphConv3 archives with different torch-cluster export ABIs."""
from io import BytesIO
from zipfile import ZipFile

import torch


def radius_edges(x, y, ptr_x, ptr_y, cutoff, limit):
    # Different point sets (periodic copies vs centers), so equal indices
    # must be retained. Central self edges are filtered by expanded index later.
    op = torch.ops.torch_cluster.radius.default
    args = (x, y, ptr_x, ptr_y, cutoff, limit, 1)
    return op(*args, False) if len(op._schema.arguments) == 8 else op(*args)


def load_model(path, device):
    import torch_cluster  # noqa: F401 -- register HPNN operators
    import torch_scatter  # noqa: F401
    try:
        return torch.jit.load(str(path), map_location=device).eval()
    except RuntimeError as exc:
        message = str(exc)
        if "torch_cluster::radius" not in message:
            raise
        # TorchScript validates the serialized radius method even though
        # Engine builds its own edges. Adapt only the known ABI mismatch.
        call = b"ops.torch_cluster.radius(x1, y1, ptr_x, ptr_y, r, max_num_neighbors, num_workers"
        if "Expected at most 7" in message:
            old, new = call + b", ignore_same_index)", call + b")"
        elif "Argument _7 not provided" in message or "Argument ignore_same_index not provided" in message:
            old, new = call + b")", call + b", False)"
        else:
            raise
        buf = BytesIO()
        changed = False
        with ZipFile(path) as src, ZipFile(buf, "w") as dst:
            for name in src.namelist():
                data = src.read(name)
                if name.endswith("/torch_cluster/radius.py") and old in data:
                    data = data.replace(old, new)
                    changed = True
                dst.writestr(name, data)
        if not changed:
            raise
        buf.seek(0)
        return torch.jit.load(buf, map_location=device).eval()
