"""Export an rsl_rl actor checkpoint to TorchScript + ONNX on CPU (no Isaac needed).
Usage: python export_cpu.py model_XXXX.pt out_dir"""
import os, sys, torch, torch.nn as nn

class Actor(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.register_buffer("mean", sd["obs_normalizer._mean"]); self.register_buffer("std", sd["obs_normalizer._std"])
        dims = [sd["mlp.0.weight"].shape[1]] + [sd[f"mlp.{i}.weight"].shape[0] for i in (0, 2, 4, 6)]
        layers = []
        for i in range(4):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < 3: layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)
        self.mlp.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})
    def forward(self, obs):
        return self.mlp((obs - self.mean) / (self.std + 0.01))

ck, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
a = Actor(torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]).eval()
x = torch.zeros(1, a.mean.shape[1])
torch.jit.script(a).save(f"{out}/policy.pt")
torch.onnx.export(a, (x,), f"{out}/policy.onnx", input_names=["obs"], output_names=["actions"], opset_version=18, dynamo=False)
print("exported", out, "obs_dim", x.shape[1])
