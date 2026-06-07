!pip uninstall -y torch torchvision torchaudio
!pip install -q torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
!pip install -q tqdm tenseal==0.3.16




RESUME         = False
CHECKPOINT_DIR = "."

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------
import os, copy, math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import tenseal as ts

# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if torch.cuda.is_available():
    try:
        DEVICE = torch.device("cuda")
        print("✅ CUDA:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("⚠ CUDA failed:", e); DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device("cpu")
print("✅ Device:", DEVICE)




HE_POLY_MOD_DEGREE = 8192
HE_COEFF_MOD_BITS  = [60, 40, 40, 60]
K_CLIENTS          = 10
C_FRACTION         = 1.0
COMM_ROUNDS        = 5
LOCAL_EPOCHS       = 400
LOCAL_BATCH        = 512
GLOBAL_ITER        = 400
PUB_BATCH          = 256
PUBLIC_SIZE        = 1000
N_ANCHORS          = 256
EMBED_DIM          = 128
TAU_T              = 0.1
TAU_S              = 0.1
SIMCLR_TAU         = 0.5
MOMENTUM_ZETA      = 0.999
LR                 = 1e-3
LINEAR_EVAL_EPOCHS = 200
LINEAR_LR          = 0.3


# TRANSFORMS

def get_simclr_transform(size=32):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.5),
        T.ToTensor(),
        T.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
    ])

def get_eval_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
    ])


# DATASETS

class TwoViewDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset; self.transform = transform
    def __len__(self): return len(self.subset)
    def __getitem__(self, idx):
        img, _ = self.subset[idx]
        return self.transform(img), self.transform(img)

class SingleViewDataset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset; self.transform = transform
    def __len__(self): return len(self.subset)
    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return self.transform(img), label


# MODEL

def get_backbone():
    net         = torchvision.models.resnet18(weights=None)
    net.conv1   = nn.Conv2d(3, 64, kernel_size=3,
                            stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    backbone    = nn.Sequential(*list(net.children())[:-1])
    return backbone, 512

class EncoderWithProj(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, feat_dim = get_backbone()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, EMBED_DIM),
            nn.BatchNorm1d(EMBED_DIM),
        )

    def forward(self, x):
        h = self.backbone(x).view(x.size(0), -1)
        return F.normalize(self.proj(h), dim=1)

    def encode(self, x):
        with torch.no_grad():
            return self.backbone(x).view(x.size(0), -1)


# NT-XENT LOSS

def nt_xent_loss(z_i, z_j, tau=0.5):
    N       = z_i.size(0)
    z       = torch.cat([z_i, z_j], dim=0)
    sim     = torch.matmul(z, z.T) / tau
    mask    = ~torch.eye(2*N, dtype=torch.bool, device=sim.device)
    sim_exp = torch.exp(sim) * mask
    pos     = torch.cat([
        torch.exp(torch.sum(z_i * z_j, dim=-1) / tau),
        torch.exp(torch.sum(z_j * z_i, dim=-1) / tau),
    ])
    return (-torch.log(pos / sim_exp.sum(dim=1))).mean()


# COMPUTE EMBEDDINGS

@torch.no_grad()
def compute_embeddings(model, loader):
    model.eval()
    embs = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        embs.append(model(x.to(DEVICE)).cpu())
    return torch.cat(embs, dim=0)


# ANCHOR-BASED SIMILARITY

def compute_anchor_similarity(pub_emb, anchor_emb, tau):
    pub_emb    = F.normalize(pub_emb, dim=1)
    anchor_emb = F.normalize(anchor_emb, dim=1)
    sim        = (pub_emb @ anchor_emb.T) / tau
    return F.softmax(sim, dim=1)


# HE HELPERS

def encrypt_rows(matrix, context):
    return [ts.ckks_vector(context, row.tolist()) for row in matrix]

def decrypt_rows(enc_rows):
    return torch.stack([
        torch.tensor(v.decrypt()) for v in enc_rows
    ]).float()

def he_aggregate(enc_list_of_lists, num_clients):
    N   = len(enc_list_of_lists[0])
    agg = list(enc_list_of_lists[0])

    for k in range(1, num_clients):
        for i in range(N):
            agg[i] = agg[i] + enc_list_of_lists[k][i]

    inv = 1.0 / num_clients
    for i in range(N):
        agg[i] = agg[i] * inv

    return agg


# CHECKPOINT  (round-level — saved after full round)

def save_checkpoint(t, global_model, momentum_model,
                    client_models, history, anchors):
    state = {
        'round'            : t,
        'client_step'      : None,          
        'global_model'     : global_model.state_dict(),
        'momentum_model'   : momentum_model.state_dict(),
        'client_models'    : [m.state_dict() for m in client_models],
        'round_acc_history': history,
        'anchors'          : anchors,
        
        'partial_enc_matrices' : [],
        'partial_anchor_embs'  : [],
        'partial_active'       : [],
    }
    torch.save(state, os.path.join(CHECKPOINT_DIR,
                                   f"ckpt_round_{t}.pth"))
    torch.save(state, os.path.join(CHECKPOINT_DIR,
                                   "ckpt_latest.pth"))
    print(f"  💾 Round checkpoint saved (round {t})")


def save_client_checkpoint(t, k_done, global_model, momentum_model,
                           client_models, history, anchors,
                           partial_enc_matrices, partial_anchor_embs,
                           active_list):
    """
    t               : current round index
    k_done          : index into active_list of the just-finished client
                      (0-based; so k_done=2 means clients 0,1,2 done)
    partial_enc_matrices : list of enc_mk collected so far (plain tensors
                           — we serialise the DECRYPTED sim matrices here
                           because TenSEAL ciphertexts aren't pickle-safe)
    partial_anchor_embs  : list of anchor_emb tensors collected so far
    active_list     : the full active client list for this round
    """
    
    decrypted_sims = [decrypt_rows(enc) for enc in partial_enc_matrices]

    state = {
        'round'            : t,
        'client_step'      : k_done,       
        'global_model'     : global_model.state_dict(),
        'momentum_model'   : momentum_model.state_dict(),
        'client_models'    : [m.state_dict() for m in client_models],
        'round_acc_history': history,
        'anchors'          : anchors,
        'partial_dec_sims' : decrypted_sims,       
        'partial_anchor_embs': partial_anchor_embs,
        'partial_active'   : active_list,
    }
    path = os.path.join(CHECKPOINT_DIR, "ckpt_latest.pth")
    torch.save(state, path)
    
    backup = os.path.join(CHECKPOINT_DIR,
                          f"ckpt_round_{t}_client_{k_done}.pth")
    torch.save(state, backup)
    print(f"    💾 Client checkpoint saved "
          f"(round {t}, client {active_list[k_done]} done "
          f"[{k_done+1}/{len(active_list)}])")


def load_checkpoint(global_model, momentum_model, client_models):
    path = os.path.join(CHECKPOINT_DIR, "ckpt_latest.pth")
    if not os.path.exists(path):
        print("⚠ No checkpoint — starting from round 1.")
        return 1, None, [], None, [], [], []

    state = torch.load(path, map_location=DEVICE)
    global_model.load_state_dict(state['global_model'])
    momentum_model.load_state_dict(state['momentum_model'])
    for k, sd in enumerate(state['client_models']):
        client_models[k].load_state_dict(sd)

    history    = state.get('round_acc_history', [])
    anchors    = state.get('anchors', None)
    last_round = state['round']
    client_step = state.get('client_step', None)   

    partial_dec_sims   = state.get('partial_dec_sims', [])
    partial_anchor_embs = state.get('partial_anchor_embs', [])
    partial_active     = state.get('partial_active', [])

    if client_step is None:
        
        print(f"✅ Resumed after completed round {last_round}")
        print(f"   History: {[f'{a:.2f}%' for a in history]}")
        return last_round + 1, None, history, anchors, [], [], []
    else:
        
        print(f"✅ Resumed mid-round {last_round} "
              f"(clients done so far: {client_step+1}/{len(partial_active)})")
        print(f"   History: {[f'{a:.2f}%' for a in history]}")
        return (last_round, client_step + 1,   # resume_from_client_idx
                history, anchors,
                partial_dec_sims, partial_anchor_embs, partial_active)



# CLIENT UPDATE

def client_update(model, local_loader, pub_loader,
                  anchor_idx, context):
    opt = torch.optim.Adam(model.parameters(), lr=LR,
                           weight_decay=1e-6)
    model.train()

    for epoch in range(LOCAL_EPOCHS):
        for x1, x2 in local_loader:
            x1, x2 = x1.to(DEVICE), x2.to(DEVICE)
            loss    = nt_xent_loss(model(x1), model(x2),
                                   tau=SIMCLR_TAU)
            opt.zero_grad(); loss.backward(); opt.step()

    pub_emb    = compute_embeddings(model, pub_loader)
    anchor_emb = pub_emb[anchor_idx]
    sim_matrix = compute_anchor_similarity(
        pub_emb, anchor_emb, tau=TAU_T
    )

    enc_mk = encrypt_rows(sim_matrix, context)
    return enc_mk, anchor_emb



# SERVER DISTILLATION

def server_distill(global_model, momentum_model,
                   enc_ensemble, anchor_emb_global,
                   pub_loader, pub_imgs_tensor):
    opt = torch.optim.Adam(global_model.parameters(), lr=LR,
                           weight_decay=1e-6)
    global_model.train()
    momentum_model.eval()

    ensemble_p = decrypt_rows(enc_ensemble).to(DEVICE)
    ensemble_p = F.softmax(ensemble_p, dim=1)

    N      = pub_imgs_tensor.size(0)
    A      = anchor_emb_global.size(0)
    idxs   = list(range(N))

    anchor_emb_global = F.normalize(
        anchor_emb_global.to(DEVICE), dim=1
    )

    for j in range(GLOBAL_ITER):
        bidx  = random.sample(idxs, min(PUB_BATCH, N))
        x_q   = pub_imgs_tensor[bidx]

        p_teacher = ensemble_p[bidx].detach()

        with torch.no_grad():
            anch_emb = F.normalize(
                momentum_model(pub_imgs_tensor[
                    torch.linspace(0, N-1, A).long()
                ]), dim=1
            )

        q_emb  = F.normalize(global_model(x_q), dim=1)
        sim_s  = (q_emb @ anch_emb.T) / TAU_S
        log_q  = F.log_softmax(sim_s, dim=1)

        loss = F.kl_div(log_q, p_teacher, reduction="batchmean")

        opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            for pq, pk in zip(global_model.parameters(),
                               momentum_model.parameters()):
                pk.data = (MOMENTUM_ZETA * pk.data
                           + (1 - MOMENTUM_ZETA) * pq.data)

    return global_model



# LINEAR EVAL

class LinearHead(nn.Module):
    def __init__(self, feat_dim, n_cls=10):
        super().__init__()
        self.fc = nn.Linear(feat_dim, n_cls)
    def forward(self, x): return self.fc(x)

def linear_eval(encoder):
    encoder.eval()
    _, feat_dim = get_backbone()

    train_loader = DataLoader(
        torchvision.datasets.CIFAR10("./data", train=True,
            download=True, transform=get_eval_transform()),
        batch_size=256, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        torchvision.datasets.CIFAR10("./data", train=False,
            download=True, transform=get_eval_transform()),
        batch_size=256, shuffle=False, num_workers=2
    )

    clf   = LinearHead(feat_dim).to(DEVICE)
    opt   = torch.optim.SGD(clf.parameters(), lr=LINEAR_LR,
                             momentum=0.9, weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=LINEAR_EVAL_EPOCHS
    )

    for _ in range(LINEAR_EVAL_EPOCHS):
        clf.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.no_grad():
                f = encoder.encode(x)
            loss = F.cross_entropy(clf(f), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    clf.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y     = x.to(DEVICE), y.to(DEVICE)
            correct  += (clf(encoder.encode(x)).argmax(1)==y).sum().item()
            total    += x.size(0)
    return 100.0 * correct / total



# MAIN

def run():

    sim_transform = get_simclr_transform()

    full_train = torchvision.datasets.CIFAR10(
        "./data", train=True, download=True, transform=None
    )
    N       = len(full_train)
    indices = list(range(N))
    random.shuffle(indices)

    pub_idx    = indices[:PUBLIC_SIZE]
    cli_idx    = indices[PUBLIC_SIZE:]

    pub_ds     = SingleViewDataset(Subset(full_train, pub_idx),
                                   sim_transform)
    pub_loader = DataLoader(pub_ds, batch_size=PUB_BATCH,
                            shuffle=False, num_workers=2,
                            pin_memory=True)

    per     = len(cli_idx) // K_CLIENTS
    clients = [
        TwoViewDataset(
            Subset(full_train, cli_idx[k*per:(k+1)*per]),
            sim_transform
        )
        for k in range(K_CLIENTS)
    ]

    global_model   = EncoderWithProj().to(DEVICE)
    momentum_model = copy.deepcopy(global_model).to(DEVICE)
    client_models  = [copy.deepcopy(global_model).to(DEVICE)
                      for _ in range(K_CLIENTS)]

    anchor_idx = torch.linspace(0, PUBLIC_SIZE-1,
                                steps=N_ANCHORS).long()

    # ---- resume ----
    start_round          = 1
    resume_client_idx    = None  
    history              = []
    saved_anchors        = None
    partial_dec_sims     = []
    partial_anchor_embs  = []
    partial_active       = []

    if RESUME:
        (start_round, resume_client_idx,
         history, saved_anchors,
         partial_dec_sims, partial_anchor_embs,
         partial_active) = load_checkpoint(
            global_model, momentum_model, client_models
        )
        if saved_anchors is not None:
            anchor_idx = saved_anchors
        if start_round > COMM_ROUNDS:
            print("✅ Already complete.")
            return global_model, history

    
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60]
    )
    context.global_scale = 2 ** 40
    context.generate_galois_keys()
    context.generate_relin_keys()

    # ---- preload public images ----
    print("⏳ Preloading public images...")
    pub_imgs = []
    for batch in pub_loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        pub_imgs.append(x)
    pub_imgs = torch.cat(pub_imgs).to(DEVICE)
    print(f"✅ Public images loaded: {pub_imgs.shape}")

    print(f"\n🚀 Starting from round {start_round} / {COMM_ROUNDS}")
    print(f"   Clients={K_CLIENTS}, LocalEpochs={LOCAL_EPOCHS}, "
          f"GlobalIter={GLOBAL_ITER}, PublicSize={PUBLIC_SIZE}, "
          f"Anchors={N_ANCHORS}")

   
    # Procedure SERVER
   
    for t in range(start_round, COMM_ROUNDS + 1):
        print(f"\n{'='*60}")
        print(f"  ROUND {t} / {COMM_ROUNDS}")
        print(f"{'='*60}")

        if t == start_round and partial_active:
            active = partial_active
            print(f"  👥 Resuming active clients: {active}")
        else:
            num_active = max(1, int(C_FRACTION * K_CLIENTS))
            active     = random.sample(range(K_CLIENTS), num_active)
            print(f"  👥 Active clients: {active}")


        if t == start_round and resume_client_idx is not None:
            enc_matrices  = [
                encrypt_rows(dec_sim, context)
                for dec_sim in partial_dec_sims
            ]
            anchor_embs   = list(partial_anchor_embs)
            start_k       = resume_client_idx
            print(f"  ♻️  Re-loaded {len(enc_matrices)} completed client(s); "
                  f"resuming from client index {start_k} in active list")
        else:
            enc_matrices  = []
            anchor_embs   = []
            start_k       = 0

        
        for ki in tqdm(range(start_k, len(active)),
                       desc=f"  Round {t} Clients",
                       initial=start_k, total=len(active)):
            k = active[ki]
            loader = DataLoader(
                clients[k], batch_size=LOCAL_BATCH,
                shuffle=True, drop_last=True, num_workers=2,
                pin_memory=True
            )
            enc_mk, anch_emb = client_update(
                client_models[k], loader, pub_loader,
                anchor_idx, context
            )
            enc_matrices.append(enc_mk)
            anchor_embs.append(anch_emb)

            
            save_client_checkpoint(
                t, ki,
                global_model, momentum_model, client_models,
                history, anchor_idx,
                enc_matrices, anchor_embs, active
            )
        
        resume_client_idx = None

        anchor_emb_avg = torch.stack(anchor_embs).mean(dim=0)  

        print("  🔐 HE aggregating similarity matrices...")
        enc_ensemble = he_aggregate(enc_matrices, len(active))

        print("  🔄 Server distillation...")
        global_model = server_distill(
            global_model, momentum_model,
            enc_ensemble, anchor_emb_avg,
            pub_loader, pub_imgs
        )

        # ---- linear eval ----
        print("  📊 Running linear eval...")
        acc = linear_eval(global_model)
        history.append(acc)
        print(f"\n  ✅ Round {t} complete — Accuracy: {acc:.2f}%")
        print(f"  📈 History: {[f'{a:.2f}%' for a in history]}")

        save_checkpoint(t, global_model, momentum_model,
                        client_models, history, anchor_idx)

        # ---- broadcast to clients ----
        for k in range(K_CLIENTS):
            client_models[k].load_state_dict(global_model.state_dict())

    final_path = os.path.join(CHECKPOINT_DIR, "flesd_final.pth")
    torch.save(global_model.state_dict(), final_path)
    print(f"\n🎉 Training complete! → {final_path}")
    print(f"📈 Final accuracy history: {[f'{a:.2f}%' for a in history]}")
    return global_model, history

# RUN

global_model, history = run()