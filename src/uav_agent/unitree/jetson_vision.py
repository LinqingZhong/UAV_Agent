"""Run native TensorRT 8.5 block engines with the checkpoint already on the Orin."""

import ctypes as C
from weakref import finalize

import torch
from torch import nn

ptr, integer = C.c_void_p, C.c_int


def load_runtime(directory):
    lib = C.CDLL(str(directory / 'libgo2trt.so'))
    for name, args, result in (
        ('open_plan', [C.c_char_p], ptr),
        ('binding_count', [ptr], integer),
        ('binding_name', [ptr, integer], C.c_char_p),
        ('half_binding', [ptr, integer], integer),
        ('set_shape', [ptr, integer, integer, C.POINTER(integer)], integer),
        ('matches_shape', [ptr, integer, integer, C.POINTER(integer)], integer),
        ('execute', [ptr, C.POINTER(ptr), ptr], integer),
        ('close_plan', [ptr], None),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result

    return lib


class Engine:
    def __init__(self, lib, directory, name):
        self.lib = lib
        self.name = name
        self.handle = lib.open_plan(str(directory / (name + '.plan')).encode())
        if not self.handle:
            raise RuntimeError('loading ' + name)
        self.close = finalize(self, lib.close_plan, self.handle)
        indices = range(lib.binding_count(self.handle))
        self.index = {lib.binding_name(self.handle, i).decode(): i for i in indices}
        if not all(lib.half_binding(self.handle, i) for i in indices):
            raise ValueError(self.index)
        self.shapes = {}
        self.calls = 0

    def dimensions(self, fn, name, shape):
        dims = (integer * len(shape))(*shape)
        if not fn(self.handle, self.index[name], len(shape), dims):
            raise ValueError((self.name, name, tuple(shape)))

    def bind(self, weights):
        pointers = (ptr * len(self.index))()
        for name, tensor in weights.items():
            self.dimensions(self.lib.matches_shape, name, tensor.shape)
            if not (tensor.is_cuda and tensor.is_contiguous() and tensor.dtype == torch.float16):
                raise ValueError(f'Invalid FP16 CUDA weight: {name}')
            pointers[self.index[name]] = tensor.data_ptr()
        return pointers

    def run(self, pointers, inputs, outputs):
        changed = False
        for name, tensor in inputs.items():
            if self.shapes.get(name) != tensor.shape:
                if not self.lib.matches_shape(
                    self.handle, self.index[name], tensor.ndim, (integer * tensor.ndim)(*tensor.shape)
                ):
                    self.dimensions(self.lib.set_shape, name, tensor.shape)
                self.shapes[name] = tensor.shape
                changed = True
            pointers[self.index[name]] = tensor.data_ptr()
        for name, tensor in outputs.items():
            if changed:
                self.dimensions(self.lib.matches_shape, name, tensor.shape)
            pointers[self.index[name]] = tensor.data_ptr()
        if not self.lib.execute(self.handle, pointers, torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('enqueue ' + self.name)
        self.calls += 1


def pack(modules, attr='weight'):
    return torch.cat([getattr(m, attr).detach() for m in modules])


class FusedVisionLayer(nn.Module):
    def __init__(self, layer, pre, post, attention):
        super().__init__()
        att, mlp = layer.attention, layer.mlp
        n1, n2 = layer.layernorm_before, layer.layernorm_after
        qkv = (att.q_proj, att.k_proj, att.v_proj)
        self.weights = {
            'n1': n1.weight,
            'b1': n1.bias,
            'wqkv': pack(qkv),
            'bqkv': pack(qkv, 'bias'),
            'wo': att.projection_layer.weight,
            'bo': att.projection_layer.bias,
            'scale1': layer.lambda_1,
            'n2': n2.weight,
            'b2': n2.bias,
            'w1': mlp.fc1.weight,
            'fc1b': mlp.fc1.bias,
            'w2': mlp.fc2.weight,
            'fc2b': mlp.fc2.bias,
            'scale2': layer.lambda_2,
        }
        self.pre, self.post, self.attention = pre, post, attention
        # Retain the tensors alongside their raw CUDA pointers for the layer's lifetime.
        self.pre_args = pre.bind({k: v for k, v in self.weights.items() if k in pre.index})
        self.post_args = post.bind({k: v for k, v in self.weights.items() if k in post.index})

    def forward(self, hidden_states):
        x = hidden_states.contiguous()
        if x.shape != (1, 1025, 1024) or not x.is_cuda or x.dtype != torch.float16:
            raise ValueError(f'Expected one FP16 CUDA tile, received {x.shape} on {x.device} ({x.dtype})')
        qkv = x.new_empty(1, 1025, 3072)
        att = torch.empty_like(x)
        y = torch.empty_like(x)
        self.pre.run(self.pre_args, {'x': x}, {'qkv': qkv})
        # Mode 3 selects eight warps and 64 keys per tile on SM87.
        rc = self.attention.run(qkv.data_ptr(), att.data_ptr(), torch.cuda.current_stream().cuda_stream, 3)
        if rc:
            raise RuntimeError(f'FP16 attention failed ({rc})')
        self.post.run(self.post_args, {'x': x, 'att': att}, {'y': y})
        return y


class Encoder:
    @torch.inference_mode()
    def __init__(self, checkpoint, runtime, joint):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, dtype=torch.float16, local_files_only=True, device_map={'': 'cuda:0'}
        ).eval()
        del self.model.model.language_model
        if hasattr(self.model, 'lm_head'):
            del self.model.lm_head
        layers = self.model.model.vision_tower.encoder.layer
        if len(layers) != 24:
            raise ValueError('Expected the 24-layer InternVL3.5-1B vision tower')
        lib = load_runtime(runtime)
        pre, post = Engine(lib, joint, 'pre'), Engine(lib, joint, 'post')
        attention = C.CDLL(str(joint / 'attn.so'))
        attention.run.argtypes = [ptr, ptr, ptr, integer]
        attention.run.restype = integer
        for index, original in enumerate(layers):
            layer = FusedVisionLayer(original, pre, post, attention)
            if index == 0:
                generator = torch.Generator(device='cuda').manual_seed(123)
                x = torch.randn(1, 1025, 1024, device='cuda', dtype=torch.float16, generator=generator) * 0.1
                expected = original(x).float()
                error = (layer(x).float() - expected).norm() / expected.norm().clamp_min(1e-9)
                if not error.item() < 0.025:
                    raise RuntimeError(f'First vision layer relative error: {error.item()}')
            layers[index] = layer
        del original
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode(self, image):
        batch = self.processor.image_processor(
            images=[image], crop_to_patches=True, max_patches=1, return_tensors='pt'
        )
        x = batch.pixel_values.to('cuda', dtype=torch.float16)
        features = self.model.get_image_features(x).float().cpu().contiguous()
        if features.numel() != 256 * 1024:
            raise RuntimeError(f'Unexpected projected shape {features.shape}')
        return features.numpy().tobytes()
