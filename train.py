#train function to train the object detection model

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.ops as ops
import torchvision.io as io
import torchvision.transforms.functional as F
import torchvision.transforms.functional as TF
import tqdm




def train(model,loaders,optimizer,label_criterion,box_criterion,device,epochs=10):
    phases = ['train','val']
    for phase in phases:
        training = phase == 'train'
        
        for epoch in range(epochs):
            loader = loaders[phase]
            model.train(training) 
            pbar = tqdm.tqdm(data_loaders[phase],
                            desc='{}ing epoch {}'.format(phase.capitalize(), epoch))
            with torch.autograd.set_grad_enabled(training):
                for i,batch in enumerate(loader):
                    images = batch['image'].to(device)
                    classes = batch['classes'].to(device)
                    bboxes = batch['bboxes'].to(device)
                    outputs = model(images)
                    


                    if training:
                        optimizer.zero_grad()
                        outputs = model(images)
                        loss = label_criterion(outputs,classes) + box_criterion(outputs,bboxes)
                        loss.backward()
                        optimizer.step()
                





'''from torch.amp import autocast, GradScaler

scaler = GradScaler()  # enable=True by default on CUDA

for x, y in loader:
    optimizer.zero_grad(set_to_none=True)

    with autocast(device_type="cuda", dtype=torch.float16):
        out = model(x)
        loss = criterion(out, y)

    scaler.scale(loss).backward()     # scales loss before backward
    scaler.step(optimizer)            # unscales grads, checks inf/nan, maybe steps
    scaler.update()      '''             # adjusts the scale for next iteration            



'''# save_and_load_onnx.py
import torch
import torch.nn as nn
import numpy as np
import onnxruntime as ort

# 1) Define a tiny model (replace with your real model)
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
        )

    def forward(self, x):
        return self.net(x)

model = TinyNet()
model.eval()

# 2) Export to ONNX (saves a local file)
dummy = torch.randn(2, 4)  # (batch=2, features=4)
onnx_path = "tinynet.onnx"

torch.onnx.export(
    model,
    dummy,
    onnx_path,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"},
    },
)

print("Saved:", onnx_path)

# 3) Load ONNX and run inference (no TensorRT)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

print("Inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
print("Outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

# Prepare input as numpy
x = np.random.randn(5, 4).astype(np.float32)  # batch=5

# Run
y = sess.run(None, {"input": x})[0]
print("y shape:", y.shape)
print(y[:2])'''