import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os

def calculate_hardware_gain(A, B, C, threshold=1e-5):
    n, m = A.shape[0], B.shape[0]
    dense_resistors = n * (n - 1) // 2
    
    A_edges = (torch.triu(A, diagonal=1) > threshold).sum().item()
    B_edges = (torch.triu(B, diagonal=1) > threshold).sum().item()
    C_edges = (C > threshold).sum().item()
    
    max_A = max(1, n * (n - 1) // 2)
    max_B = max(1, m * (m - 1) // 2)
    max_C = max(1, n * m)
    
    sp_A = (1.0 - A_edges / max_A) * 100
    sp_B = (1.0 - B_edges / max_B) * 100
    sp_C = (1.0 - C_edges / max_C) * 100
    
    proposed = A_edges + B_edges + C_edges
    reduction = (dense_resistors - proposed) / dense_resistors * 100 if dense_resistors > 0 else 0
    
    return {
        "dense": dense_resistors, "oim": proposed, "percent": reduction,
        "sp_A": sp_A, "sp_B": sp_B, "sp_C": sp_C,
        "det": f"A:{A_edges}/{max_A}, B:{B_edges}/{max_B}, C:{C_edges}/{max_C}"
    }

class OIM_ADMM_Model(nn.Module):
    def __init__(self, n, m, epsilon=1e-5):
        super().__init__()
        self.n, self.m, self.epsilon = n, m, epsilon
        self.A_raw = nn.Parameter(torch.zeros(n, n), requires_grad=False) # A стартует как константа
        self.B_raw = nn.Parameter(torch.rand(m, m) * 0.1)
        self.C_raw = nn.Parameter(torch.rand(n, m) * 0.1)

    def forward(self, mask_A=None, mask_B=None, mask_C=None):
        A = torch.relu(self.A_raw)
        B = torch.relu(self.B_raw)
        C = torch.relu(self.C_raw)
        
        if mask_A is not None: A = A * mask_A
        if mask_B is not None: B = B * mask_B
        if mask_C is not None: C = C * mask_C
        
        A = (A + A.T) / 2.0
        B = (B + B.T) / 2.0 
        
        M = torch.diag(B.sum(dim=1)) - B + torch.diag(C.sum(dim=0)) + self.epsilon * torch.eye(self.m, device=B.device)
        Y_CB = C @ torch.linalg.solve(M, C.T)
        
        return A + Y_CB, Y_CB, A, B, C

def train_admm_pipeline(J_target, n, m_max):
    model = OIM_ADMM_Model(n, m_max)
    mask_n = 1.0 - torch.eye(n, device=J_target.device)
    
    lambda_A = 0.05     
    lambda_C_group = 0.05 
    optimizer_CB = optim.Adam([model.B_raw, model.C_raw], lr=0.05)
    
    for outer_step in range(6):
        target_CB = torch.relu(J_target - model.A_raw.data)
        
        for inner_step in range(250):
            optimizer_CB.zero_grad()
            _, Y_CB, _, B, C = model()
            
            mse = torch.sum(((Y_CB - target_CB) * mask_n) ** 2)
            group_lasso_C = torch.sum(torch.norm(C, p=2, dim=0))
            
            loss = mse + lambda_C_group * group_lasso_C
            loss.backward()
            optimizer_CB.step()  

        with torch.no_grad():
            _, Y_CB, _, _, _ = model()
            residual = (J_target - Y_CB) * mask_n
            model.A_raw.data = torch.relu(residual - lambda_A)
            model.A_raw.data = (model.A_raw.data + model.A_raw.data.T) / 2.0

    with torch.no_grad():
        mask_A = (model.A_raw.data > 1e-4).float()
        mask_B = (model.B_raw.data > 1e-4).float()
        col_sums = model.C_raw.data.sum(dim=0)
        alive_cols = (col_sums > 1e-3).float()
        mask_C = (model.C_raw.data > 1e-4).float() * alive_cols.view(1, -1)
        
        model.A_raw.data *= mask_A
        model.B_raw.data *= mask_B
        model.C_raw.data *= mask_C

    model.A_raw.requires_grad = True
    optimizer_ft = optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(1000):
        optimizer_ft.zero_grad()
        Y_total, _, _, _, _ = model(mask_A, mask_B, mask_C)
        
        loss = torch.sum(((Y_total - J_target) * mask_n) ** 2)
        loss.backward()

        model.A_raw.grad *= mask_A
        model.B_raw.grad *= mask_B
        model.C_raw.grad *= mask_C
        optimizer_ft.step()
    return model


if __name__ == "__main__":
    #torch.manual_seed(42)
    for n in [25, 100, 900]:
        m_max = n
        test_cases = [
            {"name": "Белый шум ",       "J": generate_noise_J(n)},
            {"name": "Малоранговая (rank=3)",           "J": generate_low_rank_J(n, rank=3)},
            {"name": "Разреженная ",      "J": generate_sparse_J(n, sparsity=0.3)},
            {"name": "Разреженная + малоранговая",      "J": generate_mixed_J(n, rank=3)},
            {"name": "Теплицева ",           "J": generate_toeplitz_J(n)},
            {"name": "Ганкелева              ",         "J": generate_hankel_J(n)},
            {"name": "Циркулянт ",         "J": generate_circulant_J(n)},
            {"name": "Кронекер ",   "J": generate_kronecker_J(int(n ** 0.5), int(n ** 0.5))}
        ]

        for tc in test_cases:
            print(f"\ntest: {tc['name']}")
            
            old_stdout = sys.stdout
            sys.stdout = open(os.devnull, 'w')
            try:
                model = train_admm_pipeline(tc['J'], n, m_max)
                with torch.no_grad():
                    Y, _, A, B, C = model()
                    mse = torch.mean(((Y - tc['J']) * (1 - torch.eye(n))) ** 2)
            finally:
                sys.stdout = old_stdout
                
            alive = C.sum(dim=0) > 1e-4
            m_eff = alive.sum().item()
            
            hw = calculate_hardware_gain(A, B[alive, :][:, alive], C[:, alive])
            
            print(f"MSE: {mse.item():.6f}")
            print(f"m: {m_eff} (из {m_max} доступных)")
            print(f"sparsity A: {hw['sp_A']:.1f}% | B: {hw['sp_B']:.1f}% | C: {hw['sp_C']:.1f}%")
            print(f"win: {hw['percent']:.1f}%")
            