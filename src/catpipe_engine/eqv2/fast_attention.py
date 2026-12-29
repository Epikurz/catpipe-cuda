"""Packed real SO(2) inference for frozen EquiformerV2 checkpoints."""
import ctypes as ct
import functools
import os
from pathlib import Path
import subprocess
import tempfile
import torch
from torch_geometric.utils import softmax
from .fused_s2 import _factor, layout


@functools.lru_cache(None)
def _kernels(cap, lmax, mmax):
    with tempfile.TemporaryDirectory(prefix='eqv2-attention-') as tmp:
        path = str(Path(tmp)/'attention.so')
        subprocess.run([os.environ.get('NVCC','nvcc'), '-arch=sm_%d%d'%cap,
                        f'-DEQ_LMAX={lmax}',f'-DEQ_MMAX={mmax}',
                        f'-DEQ_COEFFICIENTS={len(layout(lmax, mmax)[0])}',
                        '-O3','--shared','-Xcompiler=-fPIC',
                        str(Path(__file__).with_name('attention.cu')), '-o',path],check=True)
        lib = ct.CDLL(path)
    result = []
    for name, size in [('eq_in',6),('eq_act',6),('eq_out',8),('eq_in16',6),('eq_act16',6)]:
        fn = getattr(lib,name)
        fn.argtypes = [ct.c_void_p]*size + [ct.c_int,ct.c_void_p]
        fn.restype = ct.c_int
        result.append(fn)
    return result


def _pack(conv):
    # [[R,-I],[I,R]] maps [real,imag] to the two output planes.
    matrices = []
    for m in conv.so2_m_conv:
        r, i = m.fc.weight.chunk(2)
        matrices.append(torch.cat((torch.cat((r,-i),1),torch.cat((i,r),1))).T.contiguous())
    return matrices


def _linear(x, w, half):
    if half:
        return torch.mm(x.half(),w,out_dtype=torch.float32)
    return torch.mm(x,w)


def _project(conv, packed, x, half, spans):
    y = x.view(-1).split([x.size(0)*x.size(2)*n for n in spans])
    zero = y[0].view(x.size(0),-1)
    a = (_linear(zero,packed[-1],True).add_(conv.fc_m0.bias)
         if half else conv.fc_m0(zero))
    return (a,
            *[_linear(v.view(x.size(0),-1),w,half) for v,w in zip(y[1:],packed)])


def _launch(fn, e, stream, *tensors):
    layout = [torch.float32]*len(tensors)
    if fn.__name__.startswith('eq_in'):
        layout[1:3] = [torch.long,torch.long]
    elif fn.__name__=='eq_out':
        layout[6] = torch.long
    if fn.__name__.endswith('16'):
        layout[-1] = torch.float16
    if any(not t.is_contiguous() or t.device!=tensors[0].device or t.dtype!=dtype
           for t,dtype in zip(tensors,layout)):
        raise ValueError('Unexpected CUDA buffer layout')
    code = fn(*(a.data_ptr() for a in tensors), e, stream)
    if code:
        raise RuntimeError(f'{fn.__name__} launch error {code}')


class PackedAttention:
    """One adapter per model. Install once after loading weights and freezing."""
    def __init__(self, model, half=False):
        self.device = next(model.parameters()).device
        if self.device.type!='cuda' or model.training or any(p.requires_grad or p.dtype!=torch.float32 or
                                 p.device!=self.device for p in model.parameters()):
            raise ValueError('Use a frozen FP32 model on one CUDA device')
        self.layers = [block.ga for block in model.blocks]+[model.force_block]
        self.enabled = True
        self.calls = 0
        self.half = half
        self.saved = []
        self.weights = {}
        self.lmax, = model.lmax_list
        self.mmax, = model.mmax_list
        L, M = self.lmax, self.mmax
        if (L, M) not in {(4, 2), (6, 2), (6, 3)} or model.sphere_channels != 128:
            raise ValueError("Unsupported packed spherical layout")
        orders, permutation = layout(L, M)
        self.full = (L+1)**2
        self.reduced = len(orders)
        self.radial = (self.reduced + L+1)//2
        self.spans = [L+1] + [2*(L+1-m) for m in range(1, M+1)]
        self.packed_dtype = torch.float16 if half else torch.float32
        for a in self.layers:
            p, q = a.so2_conv_1,a.so2_conv_2
            if (a.use_m_share_rad or not a.use_atom_edge_embedding or a.use_gate_act
                or not a.use_sep_s2_act or a.use_s2_act_attn
                or (a.num_heads,a.attn_alpha_channels,a.attn_value_channels)!=(8,64,16)
                or (p.fc_m0.in_features,p.fc_m0.out_features)!=((L+1)*256,(L+1)*64+576)
                or (q.fc_m0.in_features,q.fc_m0.out_features)!=((L+1)*64,(L+1)*128)
                or a.mappingReduced.to_m.argmax(1).tolist()!=permutation):
                raise ValueError('Incompatible attention projections or harmonic order')
            for conv,cin,cout in ((p,256,64),(q,64,128)):
                dimensions = [(n*cin,n*cout) for n in self.spans[1:]]
                if [(2*m.fc.in_features,m.fc.out_features) for m in conv.so2_m_conv]!=dimensions:
                    raise ValueError('Unsupported SO(2) projection dimensions')
            w = [_pack(p),_pack(q)]
            if half:
                w = [[x.half() for x in pair]+[conv.fc_m0.weight.T.half().contiguous()]
                     for pair,conv in zip(w,(p,q))]
            self.weights[a] = w
        grid = self.layers[0].SO3_grid[L][M]
        self.grid = torch.cat([_factor(grid.to_grid_mat, orders),_factor(grid.from_grid_mat, orders)]).to(self.device)
        self.ffn = {}
        self.mlp = {}
        for layer in [b.ffn for b in model.blocks]+[model.energy_block]:
            if not layer.use_grid_mlp or not layer.use_sep_s2_act:
                raise ValueError('Expected the OC20 grid MLP')
            if half:
                self.mlp[layer] = [op.weight.T.half().contiguous() for op in layer.grid_mlp[::2]]
            grid = layer.SO3_grid[L][L]
            self.ffn[layer] = (grid.to_grid_mat.reshape(-1,self.full).contiguous(),
                               grid.from_grid_mat.reshape(-1,self.full).T.contiguous())
        # Check every shape before compiling or patching the model.
        self.ops = _kernels(torch.cuda.get_device_capability(self.device), L, M)
        if half:
            self.ops = (self.ops[3], self.ops[4], self.ops[2])
        self.ready = torch.cuda.current_stream(self.device).record_event()
        for layer in self.ffn:
            self.saved.append((layer, layer.forward))
            layer.forward = functools.partial(self._ffn, layer, layer.forward)
        for block in model.blocks:
            if block.drop_path is not None:
                layer = block.drop_path
                self.saved.append((layer, layer.forward))
                layer.forward = functools.partial(self._drop, layer, layer.forward)
        for layer in self.layers:
            self.saved.append((layer,layer.forward))
            layer.forward = functools.partial(self.forward,layer,layer.forward)

    def _ffn(self, layer, old, input_embedding):
        x = input_embedding.embedding
        if (not self.enabled or layer.training or not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled() or x.device != self.device or x.dtype != torch.float32):
            return old(input_embedding)
        to_grid, from_grid = self.ffn[layer]
        scalars = layer.scalar_mlp(x[:, :1])
        hidden = layer.so3_linear_1(input_embedding)
        # Multiplication by the complete basis needs no index selection.
        y = torch.matmul(to_grid, hidden.embedding)
        if self.half:
            weights = self.mlp[layer]
            z = y.reshape(-1,y.size(-1)).half()
            for weight in weights[:-1]:
                z = torch.nn.functional.silu(z @ weight, inplace=True)
            y = torch.mm(z,weights[-1],out_dtype=torch.float32).view_as(y)
        else:
            for i,op in enumerate(layer.grid_mlp):
                y = torch.nn.functional.silu(y, inplace=True) if i in (1,3) else op(y)
        hidden.embedding = torch.matmul(from_grid, y)
        hidden.embedding[:, :1] = scalars
        return layer.so3_linear_2(hidden)

    def _drop(self, layer, old, x, batch):
        # GraphDropPath builds an all-ones mask and synchronizes batch.max() in eval.
        return x if self.enabled and not layer.training else old(x,batch)

    def remove(self):
        for layer,old in self.saved:
            layer.forward = old
        self.saved.clear()

    def forward(self,a,original,x,atomic_numbers,edge_distance,edge_index,node_offset=0):
        v = x.embedding
        e = edge_index.size(1)
        if (not self.enabled or a.training or not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled() or v.device!=self.device or node_offset!=0
            or v.shape[1:]!=(self.full,128) or v.dtype!=torch.float32
            or edge_index.shape!=(2,e) or edge_index.dtype!=torch.long or edge_index.device!=v.device
            or not 0<e<300000 or not 0<len(v)<300000):
            return original(x,atomic_numbers,edge_distance,edge_index,node_offset)
        with torch.cuda.device(v.device):
            return self._attention(a,x,atomic_numbers,edge_distance,edge_index)

    def _attention(self,a,x,z,dist,edges):
        current = torch.cuda.current_stream()
        if not torch.cuda.is_current_stream_capturing():
            current.wait_event(self.ready)
        stream = current.cuda_stream
        src,dst = edges.contiguous().unbind()
        e,n = len(src),len(x.embedding)
        p,q = a.so2_conv_1,a.so2_conv_2
        w1,w2 = self.weights[a]
        wigner = a.SO3_rotation[0].wigner.contiguous()
        edge = torch.cat([dist,a.source_embedding(z[src]),a.target_embedding(z[dst])],1)
        radial = p.rad_func(edge).contiguous()
        if (radial.shape!=(e,self.radial*256) or wigner.shape!=(e,self.full,self.full) or
            any(t.device!=self.device or t.dtype!=torch.float32 for t in (radial,wigner))):
            raise RuntimeError('Unexpected attention inputs')
        buf = radial.new_empty((e,self.reduced,256),dtype=self.packed_dtype)
        _launch(self.ops[0],e,stream,x.embedding.contiguous(),src,dst,wigner,radial,buf)
        del radial,edge
        m = _project(p,w1,buf,self.half,self.spans)
        if self.mmax == 2:
            m = (*m, m[0])  # Unused fourth pointer in the common CUDA ABI.
        del buf
        hidden = m[0].new_empty((e,self.reduced,64),dtype=self.packed_dtype)
        _launch(self.ops[1],e,stream,*m,self.grid,hidden)
        alpha = a.alpha_act(a.alpha_norm(m[0][:,:512].view(e,8,64)))
        alpha = softmax(torch.einsum('bik,ik->bi',alpha,a.alpha_dot),dst,num_nodes=n)
        del m
        values = _project(q,w2,hidden,self.half,self.spans)
        if self.mmax == 2:
            values = (*values, values[0])
        result = values[0].new_zeros((n,self.full,128))
        _launch(self.ops[2],e,stream,*values,alpha.contiguous(),wigner,dst,result)
        out = type(x)(0,[self.lmax],128,x.device,x.dtype)
        out.set_embedding(result)
        self.calls += 1
        return a.proj(out)
