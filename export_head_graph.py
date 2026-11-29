"""Export SwingTrace YOLO11m as a compact graph referencing its original checkpoint.
Usage: python export_head_graph.py /path/to/best.pt head-model.json
Requires ultralytics 8.3.220, torch, numpy and onnx. Model license: AGPL-3.0.
"""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import zipfile
import numpy as np
import onnx
import torch
from ultralytics import YOLO

path, output = map(Path, sys.argv[1:])
raw = path.read_bytes()
checksum = hashlib.sha256(raw).hexdigest()
if checksum != 'fcda5469a9cede0d4745d15dc797cd2ebcca4bda8b4e7e717b0b8c00a56d8744':
    raise ValueError("Unexpected SwingTrace checkpoint")
torch.set_num_threads(2)
model = YOLO(str(path)).model.float().eval()
head = model.model[-1]
head.export, head.format, head.dynamic = True, 'onnx', False
example = torch.zeros(1, 3, 384, 640)
with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
    model(example)
    filename = Path(tmp) / "head.onnx"
    torch.onnx.export(model, example, str(filename), opset_version=17,
                      input_names=['image'], output_names=['pred'], dynamo=False,
                      do_constant_folding=False)
    graph = onnx.load(filename)
indices = {}
with zipfile.ZipFile(path) as archive:
    for info in archive.infolist():
        if not info.filename.split('/')[-1].isdigit():
            continue
        data = archive.read(info)
        start = info.header_offset + 30 + sum(struct.unpack_from('<HH', raw, info.header_offset + 26))
        if data != raw[start:start+len(data)]:
            raise ValueError("Unsupported archive layout")
        if len(data) % 2 == 0:
            floats = np.frombuffer(data, dtype='<f2').astype('<f4').tobytes()
            indices[hashlib.sha256(floats).digest()] = [start, len(data)//2]
spans, size = [], 0
for tensor in graph.graph.initializer:
    blob = tensor.raw_data
    hit = indices.get(hashlib.sha256(blob).digest())
    if tensor.data_type == 1 and len(blob) > 32 and hit:
        spans.append(hit)
        onnx.external_data_helper.set_external_data(tensor, 'weights.bin', offset=size, length=len(blob))
        tensor.ClearField('raw_data')
        size += len(blob)
encoded = base64.b64encode(gzip.compress(graph.SerializeToString(), mtime=0)).decode()
output.write_text(json.dumps(dict(graph=encoded,spans=spans,bytes=size,hash=checksum),separators=(',',':')))
