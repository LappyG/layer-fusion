import re

def create_builder():
    with open("/Users/mananawasthi/option_B/build_icml_notebook.py", "r") as f:
        src = f.read()

    # 1. Update the default output notebook file name
    src = src.replace("out_path = \"/Users/mananawasthi/option_B/icml_ablation_study.ipynb\"", "out_path = \"/Users/mananawasthi/option_B/great_one_.ipynb\"")
    src = src.replace("[Success] Generated notebook saved successfully to: /Users/mananawasthi/option_B/icml_ablation_study.ipynb", "[Success] Generated notebook saved successfully to: /Users/mananawasthi/option_B/great_one_.ipynb")
    src = src.replace("icml_ablation_study.ipynb", "great_one_.ipynb")

    # 2. Update default backbone to roberta-large
    src = src.replace('"roberta-base"', '"roberta-large"')
    src = src.replace('roberta-base', 'roberta-large')

    # 3. Add matmul & cudnn TF32 settings
    tf32_settings = """# --- DATA LOADER CONFIGURATION & DUAL-MODE ENGINE ---

# ==========================================
# OPTIMIZED DEFAULT SWITCH FOR NVIDIA A100 GPU
# ==========================================
FAST_DRY_RUN = False  # Set to False by default to run full-scale seeds/datasets on A100!
# ==========================================

# Enable A100 hardware-specific TensorFloat-32 (TF32) matmuls and convolutions
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print("[A100 Performance] TensorFloat-32 (TF32) matmuls and convolutions enabled!")"""
    src = src.replace('# --- DATA LOADER CONFIGURATION & DUAL-MODE ENGINE ---\n\n# ==========================================\n# OPTIMIZED DEFAULT SWITCH FOR NVIDIA A100 GPU\n# ==========================================\nFAST_DRY_RUN = False  # Set to False by default to run full-scale seeds/datasets on A100!\n# ==========================================', tf32_settings)

    # 4. Update data loader params: num_workers=8, batch_size=256
    src = src.replace("num_workers = 4 if device.type == \"cuda\" else 0", "num_workers = 8 if device.type == \"cuda\" else 0")
    src = src.replace('prepare_glue_loaders("sst2", "roberta-large", batch_size=16)', 'prepare_glue_loaders("sst2", "roberta-large", batch_size=256)')

    # 5. CPTriadicFusion upgrade: rank=32, d_boss=512, d_model=1024
    src = src.replace("def __init__(self, rank=16, d_boss=256, d_model=768):", "def __init__(self, rank=32, d_boss=512, d_model=1024):")
    src = src.replace("self.d_model = d_model", "self.d_model = d_model or 1024")

    # 6. Dynamic depth and dimension models
    # MonolithicTransformer
    monolithic_old = """class MonolithicTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_late = outputs.hidden_states[12]"""
        
    monolithic_new = """class MonolithicTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        h_late = outputs.hidden_states[num_layers]"""

    src = src.replace(monolithic_old, monolithic_new)

    # LinearConcatTransformer
    linear_concat_old = """class LinearConcatTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(3 * d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    linear_concat_new = """class LinearConcatTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.proj = nn.Linear(3 * d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(linear_concat_old, linear_concat_new)

    # WeightedLayerPoolingTransformer
    weighted_old = """class WeightedLayerPoolingTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.weights = nn.Parameter(torch.ones(3))
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    weighted_new = """class WeightedLayerPoolingTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.weights = nn.Parameter(torch.ones(3))
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(weighted_old, weighted_new)

    # LayerDropTransformer
    layerdrop_old = """class LayerDropTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, num_classes=2, drop_prob=0.2):
        super().__init__()
        self.backbone = backbone
        self.drop_prob = drop_prob
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    layerdrop_new = """class LayerDropTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, num_classes=2, drop_prob=0.2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.drop_prob = drop_prob
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(layerdrop_old, layerdrop_new)

    # ScaLearnTransformer
    scalearn_old = """class ScaLearnTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        # Router calculates weights dynamically from the final representation
        self.router = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 3)
        )
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    scalearn_new = """class ScaLearnTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.router = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 3)
        )
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(scalearn_old, scalearn_new)

    # AdapterFusionTransformer
    adapter_old = """class AdapterFusionTransformer(nn.Module):
    def __init__(self, backbone, d_model=768, bottleneck=64, num_classes=2):
        super().__init__()
        self.backbone = backbone
        
        # Bottleneck adapters for each layer
        self.adapter_early = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        self.adapter_mid   = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        self.adapter_late  = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        
        # Multi-head attention fusion query, key, value projections
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    adapter_new = """class AdapterFusionTransformer(nn.Module):
    def __init__(self, backbone, d_model=None, bottleneck=64, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        
        # Bottleneck adapters for each layer
        self.adapter_early = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        self.adapter_mid   = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        self.adapter_late  = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Linear(bottleneck, d_model))
        
        # Multi-head attention fusion query, key, value projections
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(adapter_old, adapter_new)

    # TensorFusedTransformer
    tensor_old = """class TensorFusedTransformer(nn.Module):
    def __init__(self, backbone, rank=16, d_boss=256, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=d_model)
        self.classifier = nn.Linear(d_boss, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    tensor_new = """class TensorFusedTransformer(nn.Module):
    def __init__(self, backbone, rank=32, d_boss=512, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=d_model)
        self.classifier = nn.Linear(d_boss, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(tensor_old, tensor_new)

    # ResidualTensorFusedTransformer
    residual_old = """class ResidualTensorFusedTransformer(nn.Module):
    def __init__(self, backbone, rank=16, d_boss=256, d_model=768, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=d_model)
        
        # Parallel Linear Highway projecting (B, N, 3 * d_model) -> (B, N, d_boss)
        self.linear_highway = nn.Linear(3 * d_model, d_boss)
        self.highway_norm = nn.LayerNorm(d_boss)
        
        # Learnable scalar gate parameter (initialized to 0.1)
        self.triadic_gate = nn.Parameter(torch.tensor(0.1))
        self.classifier = nn.Linear(d_boss, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_early, h_mid, h_late = outputs.hidden_states[4], outputs.hidden_states[8], outputs.hidden_states[12]"""

    residual_new = """class ResidualTensorFusedTransformer(nn.Module):
    def __init__(self, backbone, rank=32, d_boss=512, d_model=None, num_classes=2):
        super().__init__()
        self.backbone = backbone
        d_model = d_model or backbone.config.hidden_size
        self.fusion = CPTriadicFusion(rank=rank, d_boss=d_boss, d_model=d_model)
        
        # Parallel Linear Highway projecting (B, N, 3 * d_model) -> (B, N, d_boss)
        self.linear_highway = nn.Linear(3 * d_model, d_boss)
        self.highway_norm = nn.LayerNorm(d_boss)
        
        # Learnable scalar gate parameter (initialized to 0.1)
        self.triadic_gate = nn.Parameter(torch.tensor(0.1))
        self.classifier = nn.Linear(d_boss, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        num_layers = self.backbone.config.num_hidden_layers
        early_idx = num_layers // 3
        mid_idx = 2 * (num_layers // 3)
        late_idx = num_layers
        h_early, h_mid, h_late = outputs.hidden_states[early_idx], outputs.hidden_states[mid_idx], outputs.hidden_states[late_idx]"""

    src = src.replace(residual_old, residual_new)

    # 7. Update parameters inside execute_multi_seed_benchmark
    src = src.replace('TensorFusedTransformer(b, rank=16, d_boss=256)', 'TensorFusedTransformer(b, rank=32, d_boss=512)')
    src = src.replace('ResidualTensorFusedTransformer(b, rank=16, d_boss=256)', 'ResidualTensorFusedTransformer(b, rank=32, d_boss=512)')

    # 8. Modern high-speed A100 training loop with bfloat16
    training_loop_old = """def train_and_eval_single(model, train_loader, val_loader, lr=2e-5, epochs=3 if not FAST_DRY_RUN else 1):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # A100 GPU Mixed Precision Speedup
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))
    
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # Enable Autocast for half-precision speedup on A100 Tensor Cores
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
    # Evaluation
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                logits, _ = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="binary" if len(set(all_labels)) <= 2 else "macro")
    return acc, f1"""

    # We use dynamic torch.compile here if CUDA is active!
    training_loop_new = """def train_and_eval_single(model, train_loader, val_loader, lr=2e-5, epochs=5 if not FAST_DRY_RUN else 1):
    model = model.to(device)
    
    # Compiling model using PyTorch 2.0 dynamic Triton compilation
    if hasattr(torch, "compile") and device.type == "cuda" and not FAST_DRY_RUN:
        try:
            print("[A100 Performance] Compiling model with torch.compile() for fused operations...")
            compiled_model = torch.compile(model)
        except Exception as e:
            print(f"[A100 Compiler Warning] torch.compile failed, falling back: {e}")
            compiled_model = model
    else:
        compiled_model = model
        
    optimizer = torch.optim.AdamW(compiled_model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(1, epochs + 1):
        compiled_model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # Autocast with native bfloat16 on A100 GPU
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits, _ = compiled_model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                
            loss.backward()
            optimizer.step()
            
    # Evaluation
    compiled_model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits, _ = compiled_model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="binary" if len(set(all_labels)) <= 2 else "macro")
    return acc, f1"""

    src = src.replace(training_loop_old, training_loop_new)

    # 9. Dynamic MockBackbone in Verification
    mock_backbone_old = """    class MockBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 768)
        def forward(self, input_ids, attention_mask, output_hidden_states=True):
            # Generates mock layers
            h = self.linear(input_ids.float().unsqueeze(-1).expand(-1, -1, 10))
            hidden_states = [h] * 13 # 12 layers + embedding
            class MockOutput:
                def __init__(self, hs): self.hidden_states = hs
            return MockOutput(hidden_states)
            
    backbone = MockBackbone()
    model = ResidualTensorFusedTransformer(backbone, rank=16, d_boss=256)"""

    mock_backbone_new = """    class MockBackbone(nn.Module):
        def __init__(self, d_model=1024, num_layers=24):
            super().__init__()
            self.linear = nn.Linear(10, d_model)
            self.num_layers = num_layers
        def forward(self, input_ids, attention_mask, output_hidden_states=True):
            # Generates mock layers
            h = self.linear(input_ids.float().unsqueeze(-1).expand(-1, -1, 10))
            hidden_states = [h] * (self.num_layers + 1)
            class MockOutput:
                def __init__(self, hs): self.hidden_states = hs
            return MockOutput(hidden_states)
            
    backbone = MockBackbone(d_model=1024, num_layers=24)
    model = ResidualTensorFusedTransformer(backbone, rank=32, d_boss=512)"""

    src = src.replace(mock_backbone_old, mock_backbone_new)
    
    # 10. Update the output text in verify_gradient_and_activation_flow
    src = src.replace("model(input_ids, attention_mask)", "model(input_ids, attention_mask)")
    src = src.replace("logits, (h4, h8, h12) = model(input_ids, attention_mask)", "logits, (h_early, h_mid, h_late) = model(input_ids, attention_mask)")
    src = src.replace("model.fusion.W_early.grad.norm().item()", "model.fusion.W_early.grad.norm().item()")
    src = src.replace("Unbiased CKA Alignment (L4 vs L12)", "Unbiased CKA Alignment (L8 vs L24)")
    src = src.replace("L4 vs L12", "L8 vs L24")
    src = src.replace("Layer 4 Projection", "Layer 8 Projection")
    src = src.replace("early_proj_grad = model.fusion.W_early.grad.norm().item()", "early_proj_grad = model.fusion.W_early.grad.norm().item()")

    # 11. Now, programmatically inject the Google Drive and LaTeX table exporter cell into the notebook builder!
    # In build_icml_notebook.py, the notebook dictionary is populated and written.
    # Let's see: we want to append the storage cells to the notebook.
    # Let's find: `with open(out_path, "w") as f:`
    drive_inject_code = r'''    # ==========================================
    # CELL 12: PERSISTENCE STORAGE EXPORTER
    # ==========================================
    add_code(r"""# --- GOOGLE DRIVE & LOCAL DRIVE PERSISTENCE STORAGE ---
import os
import shutil
import json
import numpy as np
import scipy.stats as stats

# Default storage folder name
drive_path = "./great_one_results"

# 1. Programmatically detect and mount Google Drive if executing in Google Colab
try:
    from google.colab import drive
    print("[Storage] Google Colab detected! Programmatically mounting Google Drive...")
    drive.mount('/content/drive', force_remount=True)
    drive_path = "/content/drive/MyDrive/great_one_results"
except ImportError:
    print("[Storage] Local GPU Server / Jupyter environment detected. Saving outputs to local workspace.")

# 2. Ensure results target folder exists
os.makedirs(drive_path, exist_ok=True)
print(f"[Storage] Target destination directory secured: {drive_path}")

# 3. Save raw statistics and seed outputs to JSON
stats_file = os.path.join(drive_path, "statistical_results.json")
serializable_results = {}
for k, (accs, f1s) in benchmark_results.items():
    serializable_results[k] = {
        "accuracy_seeds": [float(x) for x in accs],
        "f1_seeds": [float(x) for x in f1s],
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s))
    }

with open(stats_file, "w") as f:
    json.dump(serializable_results, f, indent=4)
print(f"[Storage] Saved raw JSON benchmark statistics to: {stats_file}")

# 4. Copy all generated 300 DPI publication plots to Drive/Storage
visuals = [
    "icml_performance_bars.png",
    "icml_cka_heatmaps.png",
    "icml_svd_decay.png",
    "icml_attention_entropy.png",
    "icml_sweep_heatmap.png"
]

for visual in visuals:
    if os.path.exists(visual):
        dest = os.path.join(drive_path, visual)
        shutil.copy(visual, dest)
        print(f"[Storage] Copied visual plot '{visual}' -> '{dest}'")
    else:
        print(f"[Warning] Visual plot '{visual}' was not found in current directory to copy.")

# 5. Export pre-formatted LaTeX Table for direct paper drafting
latex_file = os.path.join(drive_path, "icml_results_table.tex")
with open(latex_file, "w") as f:
    f.write(r"% ====================================================================" + "\n")
    f.write(r"% ICML ABLATION STUDY RESULTS LATEX TABLE (AUTO-GENERATED)" + "\n")
    f.write(r"% ====================================================================" + "\n")
    f.write(r"\begin{table}[t]" + "\n")
    f.write(r"\centering" + "\n")
    f.write(r"\caption{Statistical comparison of layer fusion strategies on SST-2 over 5 seeds.}" + "\n")
    f.write(r"\label{tab:ablation_results}" + "\n")
    f.write(r"\begin{tabular}{lccc}" + "\n")
    f.write(r"\toprule" + "\n")
    f.write(r"Architecture & Accuracy (Mean $\pm$ Std) & F1-Score (Mean $\pm$ Std) & $p$-value \\" + "\n")
    f.write(r"\midrule" + "\n")
    
    ours_accs = benchmark_results["Residual Triadic (Ours)"][0]
    for name, (accs, f1s) in benchmark_results.items():
        mu_acc, std_acc = np.mean(accs), np.std(accs)
        mu_f1, std_f1 = np.mean(f1s), np.std(f1s)
        if name != "Residual Triadic (Ours)":
            p_val = stats.ttest_rel(ours_accs, accs).pvalue
            p_str = f"{p_val:.5f}" if p_val >= 0.001 else r"$< 0.001$"
        else:
            p_str = "N/A"
        
        # Highlight our best model in bold
        if "Ours" in name:
            f.write(rf"\textbf{{{name}}} & \textbf{{{mu_acc:.4f} $\pm$ {std_acc:.4f}}} & \textbf{{{mu_f1:.4f} $\pm$ {std_f1:.4f}}} & {p_str} \\" + "\n")
        else:
            f.write(rf"{name} & {mu_acc:.4f} $\pm$ {std_acc:.4f} & {mu_f1:.4f} $\pm$ {std_f1:.4f} & {p_str} \\" + "\n")
            
    f.write(r"\bottomrule" + "\n")
    f.write(r"\end{tabular}" + "\n")
    f.write(r"\end{table}" + "\n")
print(f"[Storage] Exported pre-formatted LaTeX table to: {latex_file}")
print("\n[Storage Status: ALL RESULTS PERSISTED IN TARGET GOOGLE DRIVE / LOCAL DIRECTORY]")
""")

    # Write notebook file'''
    
    src = src.replace("    # Write notebook file", drive_inject_code)

    # Write out build_great_one_notebook.py
    with open("/Users/mananawasthi/option_B/build_great_one_notebook.py", "w") as f:
        f.write(src)
    print("[Success] build_great_one_notebook.py generated successfully!")

if __name__ == "__main__":
    create_builder()
